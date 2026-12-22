add_executable(tests
		tests.cpp
		tomo_engine.cpp
		multibody_host_mem.cpp
		bp_compact.cpp
		io_cache_hygiene.cpp
		cpu_skip_align.cpp
		warp_pipeline.cpp
	)

target_compile_definitions(tests PRIVATE CATCH_CONFIG_NO_POSIX_SIGNALS)

add_dependencies(tests relion_lib)
target_link_libraries(tests relion_lib ${FFTW_LIBRARIES} ${TIFF_LIBRARIES} ${MPI_LIBRARIES} ${CMAKE_DL_LIBS})
if (ALTCPU AND TBB_LIBRARIES)
	target_link_libraries(tests ${TBB_LIBRARIES})
endif()
if (SYCL)
	target_link_libraries(tests relion_sycl_util sycl OpenCL)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")

target_include_directories(tests PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/tests ${FFTW_INCLUDES})
if (DEFINED random123_SOURCE_DIR)
	target_include_directories(tests PRIVATE ${random123_SOURCE_DIR}/include)
endif()

find_package(OpenMP)
if (OPENMP_FOUND)
	set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
	set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
	set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()

add_test(NAME relion_tests COMMAND tests)
