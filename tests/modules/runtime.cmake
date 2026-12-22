add_executable(test_runtime_host
  "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_runtime_host.cpp"
  "${CMAKE_SOURCE_DIR}/src/server/http_server.cpp"
)
target_link_libraries(test_runtime_host PRIVATE ait_runtime)
target_include_directories(test_runtime_host PRIVATE "${CMAKE_SOURCE_DIR}/src/host")
add_test(NAME test_runtime_host COMMAND test_runtime_host)
