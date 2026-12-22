# Core C++20 unit tests (runs on both Linux CUDA hosts and macOS host-only builds)
add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE ait_core)
add_test(NAME test_core COMMAND test_core)

add_executable(verify_pack_cpp verify_pack_cpp.cpp)
target_link_libraries(verify_pack_cpp PRIVATE ait_core)

# Extension hook for parallel workers (@kernels, @runtime-host, @verifier):
# Drop additional *.cmake files under tests/modules/ or add targets below without conflicts.
file(GLOB AIT_EXTRA_TEST_MODULES "${CMAKE_CURRENT_SOURCE_DIR}/modules/*.cmake")
foreach(mod_file ${AIT_EXTRA_TEST_MODULES})
  include(${mod_file})
endforeach()
