# ucl_xbox.dll: hakuX with UCL's processor, front end and system layer. build.py fetches the sources
# and calls this:
#
#   HAKUX_DIR        `core` of XPSemu at the pinned revision, with patches/ applied
#   HAKUX_DEPS       the folder of the libraries in pins.env
#   HAKUX_REV        for the log
#   UCL_XBOX_CPU     the library of cpu/, built by cargo
#   UCL_XBOX_PS5     for Wine on a PlayStation 5, whose pages have 16 KiB (src/large_pages.h)
cmake_minimum_required(VERSION 3.24)
project(ucl_xbox C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

foreach(_variable HAKUX_DIR HAKUX_DEPS UCL_XBOX_CPU)
  if(NOT ${_variable})
    message(FATAL_ERROR "${_variable} is not set: build with build.py")
  endif()
endforeach()
set(_native "${HAKUX_DIR}/native")
set(_hle "${HAKUX_DIR}/hw/xbox/hle")
set(_vsh "${HAKUX_DEPS}/subprojects/nv2a_vsh_cpu/src")

find_package(Threads REQUIRED)
if(WIN32)
  set(ZLIB_USE_STATIC_LIBS ON) # (CMake 3.24)
endif()
find_package(ZLIB REQUIRED)

set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_CTEST OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${HAKUX_DEPS}/glslang" glslang EXCLUDE_FROM_ALL)

# hakuX's own files. Those left out: its front ends, its processor (cpu/ takes its place) and the
# network that needs libslirp.
file(GLOB_RECURSE _hakux CONFIGURE_DEPENDS "${_native}/*.c" "${_hle}/*.c")
list(FILTER _hakux EXCLUDE REGEX "/native/(app|run|cpu|net/slirp)/|/native/net/nat\\.c$")
if(WIN32) # these use POSIX sockets
  list(FILTER _hakux EXCLUDE REGEX "/native/net/(lan|kai)\\.c$")
endif()
list(APPEND _hakux "${_native}/app/present.c")

add_library(ucl_xbox_objects OBJECT
  ${_hakux}
  "${_vsh}/nv2a_vsh_disassembler.c"
  "${_vsh}/nv2a_vsh_cpu.c"
  "${_vsh}/nv2a_vsh_emulator.c"
  "${_vsh}/nv2a_vsh_emulator_execution_state.c"
  "${HAKUX_DEPS}/volk/volk.c"
  "${HAKUX_DEPS}/spirv_reflect/spirv_reflect.c"
  src/fault.c
  src/kernel_more.c
  src/large_pages.c
  src/log.c
  src/no_net.c
  src/not_ps5.c
  src/sound.c
  src/ucl_core_xbox.c
  src/window.c
)
if(UCL_XBOX_PS5)
  target_compile_definitions(ucl_xbox_objects PUBLIC XOG_LARGE_PAGES=1)
  target_include_directories(ucl_xbox_objects PRIVATE "${HAKUX_DIR}/../ps5/src") # vmblocks_ps5.inc
endif()
if(WIN32)
  target_sources(ucl_xbox_objects PRIVATE win/mman.c win/posix.c)
  target_include_directories(ucl_xbox_objects BEFORE PUBLIC win/include)
  target_compile_definitions(ucl_xbox_objects PUBLIC _WIN32_WINNT=0x0A00)
  # Structures with bit fields laid out as on the systems hakuX is written for.
  target_compile_options(ucl_xbox_objects PUBLIC
    "$<$<COMPILE_LANGUAGE:C>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/win/include/ucl_win.h>"
    -mno-ms-bitfields)
endif()
target_include_directories(ucl_xbox_objects PUBLIC
  compat
  src
  ..
  "${HAKUX_DIR}"
  "${_native}/compat/glib"
  "${HAKUX_DIR}/external/fex/External/xxhash"
  "${HAKUX_DEPS}/vulkan/include"
  "${HAKUX_DEPS}" # subprojects/nv2a_vsh_cpu
  "${HAKUX_DEPS}/glslang"
  "${HAKUX_DEPS}/spirv_reflect"
  "${HAKUX_DEPS}/vma/include"
  "${HAKUX_DEPS}/volk"
)
target_compile_definitions(ucl_xbox_objects
  PUBLIC _GNU_SOURCE _FILE_OFFSET_BITS=64 VK_NO_PROTOTYPES CONFIG_VULKAN=1 HAKUX_HLE_GPU=1 HAKUX_NATIVE_CORE=1 HLE_HOST_TEST
  PRIVATE UCL_XBOX_REV="${HAKUX_REV}"
)
target_compile_options(ucl_xbox_objects PUBLIC
  "$<$<COMPILE_LANGUAGE:C>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/compat/ucl_xbox.h>")
# hakuX is written without regard to strict aliasing in places, and its warnings are its own.
target_compile_options(ucl_xbox_objects PRIVATE -fno-strict-aliasing)
set_source_files_properties(${_hakux} PROPERTIES COMPILE_OPTIONS "-w")
target_link_libraries(ucl_xbox_objects PUBLIC glslang SPIRV glslang-default-resource-limits ZLIB::ZLIB Threads::Threads)

add_library(ucl_xbox_core INTERFACE)
target_link_libraries(ucl_xbox_core INTERFACE ucl_xbox_objects $<TARGET_OBJECTS:ucl_xbox_objects> "${UCL_XBOX_CPU}" ${CMAKE_DL_LIBS})
if(WIN32)
  target_link_libraries(ucl_xbox_core INTERFACE ws2_32 ole32 winmm bcrypt synchronization ntdll userenv -static -s)
else()
  target_link_libraries(ucl_xbox_core INTERFACE m)
endif()

add_library(ucl_xbox SHARED src/empty.c)
set_target_properties(ucl_xbox PROPERTIES PREFIX "")
target_link_libraries(ucl_xbox PRIVATE ucl_xbox_core)

# Runs a title without UCL and saves pictures of it.
add_executable(xbox_run EXCLUDE_FROM_ALL test/run.c "${_native}/run/capture.c")
target_link_libraries(xbox_run PRIVATE ucl_xbox_core)

# The functions of src/kernel_more.c, one by one.
add_executable(kernel_test EXCLUDE_FROM_ALL test/kernel_test.c)
target_link_libraries(kernel_test PRIVATE ucl_xbox_core)
