# Build-time resource: the executable can find its kernels even when moved.
# The image is stored as little-endian 64-bit words. One initializer per byte overflows the stack of MSVC.
file(READ "${INPUT}" blob HEX)
string(LENGTH "${blob}" digits)
math(EXPR rest "${digits} % 16")
if(rest)
    math(EXPR missing "16 - ${rest}")
    string(REPEAT "0" ${missing} padding)
    string(APPEND blob "${padding}")
endif()
string(REPEAT "([0-9a-f][0-9a-f])" 8 word)
string(REGEX REPLACE "${word}" "0x\\8\\7\\6\\5\\4\\3\\2\\1ull,\n" words "${blob}")
file(WRITE "${OUTPUT}" "namespace flow { namespace detail {\nextern const unsigned long long deviceImage[] = {\n${words}};\n} }\n")
