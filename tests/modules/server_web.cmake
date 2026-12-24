add_executable(test_server_web
  "${CMAKE_CURRENT_LIST_DIR}/../test_server_web.cpp"
  "${CMAKE_SOURCE_DIR}/src/server/web_search.cpp"
)
target_link_libraries(test_server_web PRIVATE ait_host ait_core)
target_include_directories(test_server_web PRIVATE
  "${CMAKE_SOURCE_DIR}/src/host"
  "${CMAKE_SOURCE_DIR}/src/server"
)
add_test(NAME test_server_web COMMAND test_server_web)
