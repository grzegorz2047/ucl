# ucl_x360.dll: the sources and libraries of Xenia's own app with UCL's entry point in place of
# Xenia's. Added at the end of Xenia's CMakeLists.txt when UCL_CORE_DIR is set (patches/).

add_library(ucl_x360 SHARED
  src/ucl_core_x360.cc
  src/ucl_input_driver.cc
  src/titles/settings.cc
)

get_target_property(_app_sources xenia-app SOURCES)
list(FILTER _app_sources EXCLUDE REGEX "(main_init|windowed_app_main)_(win|posix)\\.cc$|\\.rc$|\\.manifest$")
target_sources(ucl_x360 PRIVATE ${_app_sources})

get_target_property(_app_libraries xenia-app LINK_LIBRARIES)
get_target_property(_app_definitions xenia-app COMPILE_DEFINITIONS)
target_link_libraries(ucl_x360 PRIVATE ${_app_libraries})
target_compile_definitions(ucl_x360 PRIVATE ${_app_definitions})

target_include_directories(ucl_x360 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/..)
xe_target_defaults(ucl_x360)

# Parts of the kernel, which patches/0002 and 0003 connect to them.
target_sources(xenia-kernel PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kinect/camera.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kinect/microphone.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/src/titles/companions.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/src/titles/players.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/src/titles/xam_fitness.cc
)
