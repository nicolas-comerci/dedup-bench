/**
 * @file memory_stream.cpp
 * @brief A seekable in-memory std::istream
 */
#include "memory_stream.hpp"

int MemoryInputStream::Buffer::underflow() {
    // All data is in memory; the only "end of data" is the buffer end. When
    // the current get-area window is exhausted, advance it (MSVC limits get
    // areas to int-sized chunks, so large buffers are exposed in windows).
    char* const current = gptr();
    if (current >= m_data + static_cast<std::size_t>(m_size)) {
        return traits_type::eof();
    }
    const std::size_t pos = static_cast<std::size_t>(current - m_data);
    setg(m_data, current, m_data + window_end(pos));
    return traits_type::to_int_type(*current);
}

std::streamsize MemoryInputStream::Buffer::showmanyc() {
    return static_cast<std::streamsize>(egptr() - gptr());
}

MemoryInputStream::Buffer::pos_type
MemoryInputStream::Buffer::seekoff(off_type off, std::ios_base::seekdir dir,
                                   std::ios_base::openmode) {
    pos_type base;
    if (dir == std::ios_base::beg) {
        base = 0;
    } else if (dir == std::ios_base::cur) {
        base = static_cast<pos_type>(gptr() - m_data);
    } else {  // std::ios_base::end
        base = static_cast<pos_type>(m_size);
    }
    const pos_type target = base + off;
    if (target < 0 || target > static_cast<pos_type>(m_size)) {
        return pos_type(traits_type::eof());
    }
    const std::size_t target_pos = static_cast<std::size_t>(target);
    setg(m_data, m_data + target_pos, m_data + window_end(target_pos));
    return target;
}

MemoryInputStream::Buffer::pos_type
MemoryInputStream::Buffer::seekpos(pos_type pos, std::ios_base::openmode) {
    if (pos < 0 || pos > static_cast<pos_type>(m_size)) {
        return pos_type(traits_type::eof());
    }
    const std::size_t target_pos = static_cast<std::size_t>(pos);
    setg(m_data, m_data + target_pos, m_data + window_end(target_pos));
    return pos;
}

MemoryInputStream::MemoryInputStream(char* data, std::size_t size)
    : std::istream(new Buffer(data, size, true)) {}

MemoryInputStream::MemoryInputStream(const char* data, std::size_t size, NonOwning)
    : std::istream(new Buffer(const_cast<char*>(data), size, false)) {}

uint64_t MemoryInputStream::size() const {
    return static_cast<const Buffer*>(rdbuf())->size();
}

const char* MemoryInputStream::data() const {
    return static_cast<const Buffer*>(rdbuf())->data();
}
