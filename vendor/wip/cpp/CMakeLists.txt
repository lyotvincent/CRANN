cmake_minimum_required(VERSION 3.15)
project(hnsw_longtail LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)

# ----- hnswlib (header-only) -----
set(HNSWLIB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/NGFix/rabitqlib/third")
if(NOT EXISTS "${HNSWLIB_ROOT}/hnswlib/hnswlib.h")
  set(HNSWLIB_ROOT "/home/lk/AnnSearch/third_party/NGFix/rabitqlib/third")
endif()
if(NOT EXISTS "${HNSWLIB_ROOT}/hnswlib/hnswlib.h")
  include(FetchContent)
  FetchContent_Declare(
    hnswlib
    GIT_REPOSITORY https://github.com/nmslib/hnswlib.git
    GIT_TAG v0.8.0
  )
  FetchContent_GetProperties(hnswlib)
  if(NOT hnswlib_POPULATED)
    FetchContent_Populate(hnswlib)
  endif()
  set(HNSWLIB_ROOT "${hnswlib_SOURCE_DIR}")
endif()

set(HNSW_LONGTAIL_COMMON_INCLUDES
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cnpy"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${HNSWLIB_ROOT}"
)

add_library(hnsw_longtail_lib STATIC
  src/lib/hnsw_longtail_api.cpp
  src/lib/pipeline_bio_lib.cpp
  third_party/cnpy/cnpy.cpp
)
target_include_directories(hnsw_longtail_lib PUBLIC ${HNSW_LONGTAIL_COMMON_INCLUDES})
target_link_libraries(hnsw_longtail_lib PUBLIC ZLIB::ZLIB Threads::Threads)

# ----- CLI tools (optional when building Python-only) -----
option(HNSW_LONGTAIL_BUILD_CLI "Build CLI executables" ON)
if(HNSW_LONGTAIL_BUILD_CLI)
  add_executable(pipeline_bio src/pipeline_bio.cpp)
  target_link_libraries(pipeline_bio PRIVATE hnsw_longtail_lib)

  add_executable(hnsw_patch_index
    src/hnsw_patch_index.cpp
    third_party/cnpy/cnpy.cpp
  )
  target_include_directories(hnsw_patch_index PRIVATE ${HNSW_LONGTAIL_COMMON_INCLUDES})
  target_link_libraries(hnsw_patch_index PRIVATE ZLIB::ZLIB Threads::Threads)

  add_executable(hnsw_multi_entry_query
    src/hnsw_multi_entry_query.cpp
    third_party/cnpy/cnpy.cpp
  )
  target_include_directories(hnsw_multi_entry_query PRIVATE ${HNSW_LONGTAIL_COMMON_INCLUDES})
  target_link_libraries(hnsw_multi_entry_query PRIVATE ZLIB::ZLIB Threads::Threads)
endif()

# ----- Python extension (scikit-build-core / manual) -----
option(HNSW_LONGTAIL_BUILD_PYTHON "Build pybind11 module" OFF)
if(HNSW_LONGTAIL_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core src/bindings/module.cpp)
  target_link_libraries(_core PRIVATE hnsw_longtail_lib)
  target_include_directories(_core PRIVATE ${HNSW_LONGTAIL_COMMON_INCLUDES})
  install(TARGETS _core DESTINATION hnsw_longtail)
endif()
