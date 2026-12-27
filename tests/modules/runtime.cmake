add_executable(test_runtime_host
  "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_runtime_host.cpp"
  "${CMAKE_SOURCE_DIR}/src/server/web_search.cpp"
  "${CMAKE_SOURCE_DIR}/src/server/http_server.cpp"
)
target_link_libraries(test_runtime_host PRIVATE ait_runtime)
target_include_directories(test_runtime_host PRIVATE
  "${CMAKE_SOURCE_DIR}/src/host"
  "${CMAKE_SOURCE_DIR}/src/server"
)
add_test(NAME test_runtime_host COMMAND test_runtime_host)

# Exact length fixtures for loopback long-context benchmarks.
add_executable(ait_chat_tokens ait_chat_tokens.cpp)
target_link_libraries(ait_chat_tokens PRIVATE ait_host)

add_executable(bench_tokenizer bench_tokenizer.cpp)
target_link_libraries(bench_tokenizer PRIVATE ait_host)

add_executable(bench_engram bench_engram.cpp)
target_link_libraries(bench_engram PRIVATE ait_host)
