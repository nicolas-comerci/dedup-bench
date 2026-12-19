/**
 * @file script_command.hpp
 * @brief Declarations for the `dedup script` benchmark subcommand and the
 * helpers it shares with the standalone driver.
 */
#ifndef _SCRIPT_COMMAND_
#define _SCRIPT_COMMAND_

#include <memory>
#include <string>

#include "config.hpp"

class Chunking_Technique;

/**
 * @brief Build the chunking method, with its hashing method attached, for a config.
 * @param config: Parsed config file
 * @return Unique pointer to the configured chunking method
 */
std::unique_ptr<Chunking_Technique> create_chunk_method(const Config& config);

/**
 * @brief Resolve a config's output_file to its final path.
 *
 * Empty or bare-filename outputs are placed under hashes_<suffix>/ derived
 * from the config directory name, so configs can be copied across benchmark
 * folders unchanged.
 */
std::string resolve_output_file(const std::string& config_path,
                                const std::string& output_file);

/**
 * @brief Entry point for `dedup script [options] <DATASET_DIR_OR_XZ_FILE>`.
 *
 * Replicates what dedup_script.sh did: runs chunking/hashing plus dedup
 * measurement for every config file in config_<suffix>/ and writes results.txt
 * in the same format. With --inmem the dataset is loaded/decompressed (for
 * .xz) exactly once and reused for every config run.
 *
 * @param argc: Argument count (excluding the "script" subcommand token)
 * @param argv: Argument vector (excluding the "script" subcommand token)
 * @return EXIT_SUCCESS or EXIT_FAILURE
 */
int run_script_command(int argc, char* argv[]);

/**
 * @brief Entry point for `dedup measure-dedup <hash_file_path>`.
 *
 * Measures dedup statistics from a hash output file, mirroring what the
 * former measure-dedup.exe printed.
 *
 * @param argc: Argument count (excluding the "measure-dedup" subcommand token)
 * @param argv: Argument vector (excluding the "measure-dedup" subcommand token)
 * @return EXIT_SUCCESS or EXIT_FAILURE
 */
int run_measure_dedup_command(int argc, char* argv[]);

#endif