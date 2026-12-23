/**
 * @file script_command.cpp
 * @brief Implementation of the `dedup script` benchmark subcommand.
 *
 * Replicates what dedup_script.sh used to do: for every *.conf file in
 * config_<suffix>/, run chunking/hashing plus dedup measurement and write
 * results.txt in the same format (plot_results.py consumes it). With --inmem,
 * the dataset is read/decompressed (for .xz) exactly once into memory and
 * reused for every config run, which removes the dominant per-config cost of
 * large datasets.
 */
#include "script_command.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "chunking_common.hpp"
#include "config.hpp"
#include "config_error.hpp"
#include "aligned_alloc.hpp"
#include "xz_stream.hpp"

namespace {

// ========== CLI parsing =============

struct ScriptOptions {
    std::string config_suffix;
    std::string dataset;
    bool silent = false;
    bool in_memory = false;
    bool no_output = false;
};

void print_script_help(std::ostream& out) {
    out << "Usage: dedup script -c <config-suffix> [OPTIONS] <DATASET_DIR_OR_XZ_FILE>"
        << std::endl;
    out << "Options:" << std::endl;
    out << "  -c, --config SUFFIX  Use config_SUFFIX/ and hashes_SUFFIX/" << std::endl;
    out << "  -t SUFFIX            Backward-compatible alias for -c" << std::endl;
    out << "  -s, --silent         Suppress progress messages" << std::endl;
    out << "  --inmem              Load the dataset once (decompressing .xz) and reuse"
        << std::endl;
    out << "                       it for every config run" << std::endl;
    out << "  --noout              Skip writing hash output files; measure dedup from"
        << std::endl;
    out << "                       memory only (faster iteration, no correctness check)"
        << std::endl;
    out << "  -h, --help           Show this help message" << std::endl;
}

bool parse_script_args(int argc, char* argv[], ScriptOptions& opts) {
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_script_help(std::cout);
            std::exit(EXIT_SUCCESS);
        } else if (arg == "-c" || arg == "--config" || arg == "-t") {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << arg << " requires a config suffix."
                          << std::endl;
                return false;
            }
            opts.config_suffix = argv[++i];
        } else if (arg == "-s" || arg == "--silent") {
            opts.silent = true;
        } else if (arg == "--inmem") {
            opts.in_memory = true;
        } else if (arg == "--noout") {
            opts.no_output = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Error: unknown option " << arg << std::endl;
            print_script_help(std::cerr);
            return false;
        } else if (!opts.dataset.empty()) {
            std::cerr << "Error: only one dataset (directory or .xz file) may be supplied."
                      << std::endl;
            return false;
        } else {
            opts.dataset = arg;
        }
    }

    if (opts.config_suffix.empty() || opts.dataset.empty()) {
        std::cerr << "Error: both a config suffix and a dataset (directory or .xz file)"
                  << " are required." << std::endl;
        print_script_help(std::cerr);
        return false;
    }
    return true;
}

// ========== In-memory dataset =============

// One dataset file held in memory. Buffers are 64-byte aligned, matching the
// alignment the chunkers' SIMD chunk_buffer() paths expect.
struct MemFile {
    std::unique_ptr<char, void (*)(void*)> buffer{nullptr, &aligned_free_64};
    const unsigned char* data = nullptr;
    uint64_t size = 0;
};

struct InMemoryDataset {
    std::vector<MemFile> files;
};

bool load_file_into_memory(const std::string& path, MemFile& out) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Failed to open " << path << " for reading" << std::endl;
        return false;
    }
    in.seekg(0, std::ios::end);
    const uint64_t size = static_cast<uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (size == 0) {
        return true;  // empty file: nothing to chunk
    }

    char* buffer = static_cast<char*>(aligned_alloc_64(size));
    if (!buffer) {
        std::cerr << "Failed to allocate " << size << " bytes for " << path
                  << std::endl;
        return false;
    }
    uint64_t total_read = 0;
    while (total_read < size) {
        const uint64_t to_read =
            std::min<uint64_t>(1ull << 20, size - total_read);
        in.read(buffer + total_read, static_cast<std::streamsize>(to_read));
        const std::streamsize got = in.gcount();
        if (got <= 0) {
            aligned_free_64(buffer);
            std::cerr << "Failed to read " << path << std::endl;
            return false;
        }
        total_read += static_cast<uint64_t>(got);
    }

    out.buffer.reset(buffer);
    out.data = reinterpret_cast<const unsigned char*>(buffer);
    out.size = size;
    return true;
}

bool load_dataset_into_memory(const std::string& path, InMemoryDataset& out) {
    if (ends_with_xz(path)) {
        XzDecompressedBuffer decompressed = decompress_xz_file(path);
        if (!decompressed.ok) {
            return false;  // decompress_xz_file() already reported the error
        }
        MemFile file;
        file.buffer.reset(decompressed.data);
        file.data = reinterpret_cast<const unsigned char*>(decompressed.data);
        file.size = decompressed.size;
        out.files.push_back(std::move(file));
        return true;
    }

    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        for (const auto& entry :
             std::filesystem::recursive_directory_iterator(path)) {
            if (std::filesystem::is_directory(entry.path())) {
                // Avoid trying to load a directory path
                continue;
            }
            MemFile file;
            if (!load_file_into_memory(entry.path().string(), file)) {
                return false;
            }
            out.files.push_back(std::move(file));
        }
        return true;
    }

    if (std::filesystem::is_regular_file(path, ec)) {
        MemFile file;
        if (!load_file_into_memory(path, file)) {
            return false;
        }
        out.files.push_back(std::move(file));
        return true;
    }

    std::cerr << path << " is not a directory or a file" << std::endl;
    return false;
}

// ========== Dedup measurement (shared by script mode and the `measure-dedup`
// subcommand; mirrors what the former measure-dedup.exe printed) =============

// Accumulates "hash,size" records and reports dedup statistics.
class DedupMeasurer {
public:
    // Add one "hash,size" record. Throws std::runtime_error on malformed lines.
    void add_record(const std::string& line) {
        const size_t idx = line.find(',');
        if (idx == std::string::npos) {
            throw std::runtime_error("malformed hash record: " + line);
        }
        const std::string hash = line.substr(0, idx);
        const uint64_t size = std::stoull(line.substr(idx + 1));
        if (m_hash_set.find(hash) == m_hash_set.end()) {
            m_hash_set.insert(hash);
            m_actual_bytes += size;
        }
        m_non_dedup_bytes += size;
        m_count++;
    }

    void report(std::ostream& out) const {
        out << "Read " << m_count << " records in total" << std::endl;
        out << "Total bytes without dedup: " << m_non_dedup_bytes << std::endl;
        out << "Total bytes with dedup: " << m_actual_bytes << std::endl;
        out.precision(4);
        out << std::setw(7) << "Dedup ratio (DER): "
            << (double)m_non_dedup_bytes / (double)m_actual_bytes << std::endl;
        out << std::setw(7) << "Space savings: "
            << (((double)m_non_dedup_bytes - (double)m_actual_bytes)
                / (double)m_non_dedup_bytes) * 100 << "%" << std::endl;
    }

private:
    uint64_t m_count = 0;
    uint64_t m_non_dedup_bytes = 0;
    uint64_t m_actual_bytes = 0;
    std::unordered_set<std::string> m_hash_set;
};

void measure_hashes(const std::vector<std::string>& hashes, std::ostream& out) {
    DedupMeasurer measurer;
    for (const auto& hash : hashes) {
        measurer.add_record(hash);
    }
    measurer.report(out);
}

// ========== Per-config execution =============

template <typename T>
std::string stream_string(const T& value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

struct ConfigRunStats {
    uint64_t chunk_count = 0;
    uint64_t total_bytes = 0;
};

// Chunk every file of an in-memory dataset through `chunk_method`, collecting
// the "hash,size" records in `hashes`. Writing them out is the caller's job
// (skipped entirely with --noout).
bool run_over_memory(const InMemoryDataset& dataset,
                     Chunking_Technique& chunk_method,
                     std::vector<std::string>& hashes,
                     ConfigRunStats& stats) {
    for (const MemFile& file : dataset.files) {
        if (file.size == 0) {
            continue;  // no chunks would be produced
        }
        chunk_method.chunk_buffer(hashes, file.data, file.size);
    }
    stats.total_bytes = 0;
    for (const MemFile& file : dataset.files) {
        stats.total_bytes += file.size;
    }
    stats.chunk_count = hashes.size();
    return true;
}

// Chunk a dataset given as a directory or single file, mirroring the standalone
// driver's behavior (including per-file .xz decompression).
bool run_over_path(const std::string& dataset_path,
                   Chunking_Technique& chunk_method,
                   std::vector<std::string>& hashes,
                   ConfigRunStats& stats) {
    auto process_file = [&](const std::filesystem::path& file_path) -> bool {
        DatasetStream ds = open_dataset_stream(file_path.string());
        if (!ds.stream && !ds.data) {
            // open_dataset_stream() already reported the error
            return false;
        }
        if (ds.data) {
            chunk_method.chunk_buffer(hashes, ds.data, ds.size);
        } else {
            chunk_method.chunk_stream(hashes, *ds.stream);
        }
        stats.total_bytes += ds.size;
        return true;
    };

    std::error_code ec;
    bool ok = true;
    if (std::filesystem::is_directory(dataset_path, ec)) {
        for (const auto& entry :
             std::filesystem::recursive_directory_iterator(dataset_path)) {
            if (std::filesystem::is_directory(entry.path())) {
                continue;
            }
            if (!process_file(entry.path())) {
                ok = false;
                break;
            }
        }
    } else if (std::filesystem::is_regular_file(dataset_path, ec)) {
        ok = process_file(dataset_path);
    } else {
        std::cerr << dataset_path << " is not a directory or a file" << std::endl;
        ok = false;
    }
    if (!ok) {
        return false;
    }

    stats.chunk_count = hashes.size();
    return true;
}

// Run one config: chunk + hash the dataset, write its hash output (unless
// --noout), and append the dedup stats and measurement to `results`. Returns
// false on failure (the caller keeps going with the next config, like
// dedup_script.sh did).
bool run_single_config(const std::string& dataset_path,
                       const std::string& config_path,
                       std::ofstream& results,
                       const InMemoryDataset* in_memory,
                       bool silent,
                       bool no_output) {
    const std::string config_file =
        std::filesystem::path(config_path).filename().string();

    // Header lines are written before the run so failures still show up in
    // results.txt, exactly like dedup_script.sh.
    results << "==================" << std::endl;
    results << config_file << std::endl;

    if (!silent) {
        std::cout << config_file << std::endl;
    }

    try {
        Config config{config_path};

        // Resolve and open the hash output, unless --noout skips all output
        // I/O and measures from memory only.
        std::string output_file;
        std::ofstream out_file;
        if (!no_output) {
            output_file =
                resolve_output_file(config_path, config.get_output_file());

            // Create the parent directory of the hash output (dedup_script.sh
            // did mkdir -p on it).
            const std::filesystem::path out_path{output_file};
            if (!out_path.parent_path().empty()) {
                std::error_code ec;
                std::filesystem::create_directories(out_path.parent_path(), ec);
            }

            out_file.open(output_file, std::ios::out | std::ios::trunc);
            if (!out_file.is_open()) {
                std::cerr << "Failed to open " << output_file << " for writing"
                          << std::endl;
                return false;
            }
        }

        std::unique_ptr<Chunking_Technique> chunk_method =
            create_chunk_method(config);

        std::vector<std::string> hashes;
        ConfigRunStats stats;
        const bool ok = in_memory
            ? run_over_memory(*in_memory, *chunk_method, hashes, stats)
            : run_over_path(dataset_path, *chunk_method, hashes, stats);
        if (!ok) {
            return false;
        }

        if (!no_output) {
            for (const auto& hash : hashes) {
                out_file << hash << std::endl;
            }
            out_file.close();

            std::error_code ec;
            if (!std::filesystem::exists(output_file, ec)) {
                std::cerr << "Error: expected hash output was not created: "
                          << output_file << std::endl;
                return false;
            }
        }

        // Print the same stats lines the standalone driver prints and append
        // everything from "Avg" onward to results.txt (dedup_script.sh's sed
        // filter).
        std::vector<std::string> stat_lines;
        stat_lines.push_back(
            "Total number of chunks: " + stream_string(stats.chunk_count));
        stat_lines.push_back(
            "Total bytes chunked: " + stream_string(stats.total_bytes));
        if (stats.chunk_count == 0) {
            std::cout << "No chunks produced." << std::endl;
        } else {
            const uint64_t total_mb = stats.total_bytes / (1024 * 1024);
            const double seconds_chunking =
                chunk_method->total_time_chunking.count() / 1000;
            const double seconds_hashing =
                chunk_method->total_time_hashing.count() / 1000;
            stat_lines.push_back(
                "Avg Chunk size: "
                + stream_string(stats.total_bytes / stats.chunk_count));
            stat_lines.push_back(
                "Chunking Throughput (MB/sec): "
                + stream_string(total_mb / seconds_chunking));
            stat_lines.push_back(
                "Hashing Throughput (MB/sec): "
                + stream_string(total_mb / seconds_hashing));
        }
        const auto avg_it = std::find_if(
            stat_lines.begin(), stat_lines.end(), [](const std::string& line) {
                return line.rfind("Avg", 0) == 0;
            });
        for (auto line = avg_it; line != stat_lines.end(); ++line) {
            results << *line << std::endl;
        }

        try {
            measure_hashes(hashes, results);
        } catch (const std::exception& e) {
            std::cerr << "Error: measurement failed for " << config_file << ": "
                      << e.what() << std::endl;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error: dedup failed for " << config_file << ": "
                  << e.what() << std::endl;
        return false;
    }
}

}  // namespace

// ========== run_measure_dedup_command =============

int run_measure_dedup_command(int argc, char* argv[]) {
    if (argc != 1) {
        std::cout << "Usage: dedup measure-dedup <hash_file_path>" << std::endl;
        return EXIT_FAILURE;
    }

    std::ifstream infile(argv[0]);
    if (infile.fail()) {
        std::cerr << "Failed to open hash file: " << argv[0] << std::endl;
        return EXIT_FAILURE;
    }

    DedupMeasurer measurer;
    try {
        std::string line;
        while (std::getline(infile, line)) {
            measurer.add_record(line);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    measurer.report(std::cout);
    return EXIT_SUCCESS;
}

// ========== run_script_command =============

int run_script_command(int argc, char* argv[]) {
    ScriptOptions opts;
    if (!parse_script_args(argc, argv, opts)) {
        return EXIT_FAILURE;
    }

    // Resolve the dataset path the way dedup_script.sh did (cd + pwd -P, i.e.
    // canonical), so results.txt records an absolute path.
    std::filesystem::path dataset_path{opts.dataset};
    std::error_code ec;
    if (std::filesystem::is_directory(dataset_path, ec)) {
        dataset_path = std::filesystem::canonical(dataset_path, ec);
    } else if (std::filesystem::is_regular_file(dataset_path, ec)) {
        dataset_path =
            std::filesystem::canonical(dataset_path.parent_path(), ec)
            / dataset_path.filename();
    } else {
        ec.clear();
    }
    if (ec || !std::filesystem::exists(dataset_path, ec)) {
        std::cerr << "Error: dataset not found (expected a directory or a .xz"
                  << " file): " << opts.dataset << std::endl;
        return EXIT_FAILURE;
    }

    const std::string config_dir = "config_" + opts.config_suffix;
    const std::string hashes_dir = "hashes_" + opts.config_suffix;

    std::error_code dir_ec;
    if (!std::filesystem::is_directory(config_dir, dir_ec)) {
        std::cerr << "Error: config directory not found: "
                  << std::filesystem::absolute(config_dir) << std::endl;
        return EXIT_FAILURE;
    }

    // Collect and sort the config files (bash glob order was alphabetical).
    std::vector<std::filesystem::path> config_files;
    for (const auto& entry : std::filesystem::directory_iterator(config_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".conf") {
            config_files.push_back(entry.path());
        }
    }
    if (config_files.empty()) {
        std::cerr << "Error: no .conf files found in "
                  << std::filesystem::absolute(config_dir) << std::endl;
        return EXIT_FAILURE;
    }
    std::sort(config_files.begin(), config_files.end());

    if (!opts.silent) {
        std::cout << "Running dedup and dedup measurement for each configuration"
                  << " file" << std::endl;
    }

    // Fresh hashes dir and results file for this run. With --noout nothing is
    // written to the hashes dir, so leave it untouched.
    if (!opts.no_output) {
        std::filesystem::remove_all(hashes_dir);
        std::filesystem::create_directories(hashes_dir);
    }

    std::ofstream results("results.txt", std::ios::out | std::ios::trunc);
    if (!results.is_open()) {
        std::cerr << "Error: failed to open results.txt for writing" << std::endl;
        return EXIT_FAILURE;
    }
    results << "Dataset path: " << dataset_path.string() << std::endl;

    // Load the dataset once and reuse it for every config when requested.
    InMemoryDataset in_memory;
    const InMemoryDataset* in_memory_ptr = nullptr;
    if (opts.in_memory) {
        if (!load_dataset_into_memory(dataset_path.string(), in_memory)) {
            std::cerr << "Error: failed to load dataset into memory: "
                      << dataset_path.string() << std::endl;
            return EXIT_FAILURE;
        }
        in_memory_ptr = &in_memory;
        if (!opts.silent) {
            uint64_t total_bytes = 0;
            for (const MemFile& file : in_memory.files) {
                total_bytes += file.size;
            }
            std::cout << "Loaded dataset into memory: " << in_memory.files.size()
                      << " files, " << total_bytes << " bytes" << std::endl;
        }
    }

    const std::string dataset_path_str = dataset_path.string();
    bool run_failed = false;
    for (const auto& config_path : config_files) {
        if (!run_single_config(dataset_path_str, config_path.string(), results,
                               in_memory_ptr, opts.silent, opts.no_output)) {
            run_failed = true;
        }
    }
    results.close();

    if (!opts.silent) {
        std::cout << "Finished. Results are stored in "
                  << std::filesystem::absolute("results.txt") << std::endl;
    }

    return run_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}