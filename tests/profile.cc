#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <random>
#include <scaluq/all.hpp>

namespace scaluq {
namespace {
void set_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
}

TEST(Profile, Lifecycle) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("scaluq-" + std::to_string(std::random_device{}()) + ".json");
    constexpr auto threshold = "SCALUQ_HOST_PARALLEL_THRESHOLD";
    set_env(threshold, "-1");
    EXPECT_THROW(initialize(), std::invalid_argument);
    EXPECT_FALSE(is_initialized());
    set_env(threshold, nullptr);
    EXPECT_THROW(load_profile(path), std::runtime_error);

    // Discover a malformed file only once, then replace it in the same session.
    std::ofstream(path) << "{";
    set_env("SCALUQ_PROFILE", path.string().c_str());
    testing::internal::CaptureStderr();
    initialize();
    initialize();
    const auto output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("ignoring profile"), std::string::npos);
    EXPECT_EQ(output.find("ignoring profile"), output.rfind("ignoring profile"));

    const auto initial = get_profile_info();
    EXPECT_EQ(initial.source, "default");
    EXPECT_TRUE(initial.path.empty());
    EXPECT_EQ(initial.threshold_source, "default");
    EXPECT_EQ(initial.host_parallel_threshold_bytes, 65536);
    EXPECT_EQ(initial.omp_threads, Kokkos::DefaultHostExecutionSpace().concurrency());

    Json profile{
        {"schema_version", 1},
        {"environment",
         {{"default_backend", initial.default_backend}, {"omp_threads", initial.omp_threads}}},
        {"host_parallel_threshold_bytes", 73}};
    std::ofstream(path) << profile;
    load_profile(path);
    EXPECT_EQ(get_profile_info().source, "explicit");
    EXPECT_EQ(get_profile_info().path, path.string());
    EXPECT_EQ(get_profile_info().threshold_source, "profile");
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 73);

    set_env(threshold, "0");
    load_profile(path);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 0);
    EXPECT_EQ(get_profile_info().threshold_source, "env");
    set_host_parallel_threshold_bytes(27);
    initialize();
    EXPECT_EQ(get_profile_info().threshold_source, "manual");
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 27);

    profile["environment"]["omp_threads"] = initial.omp_threads + 1;
    std::ofstream(path) << profile;
    EXPECT_THROW(load_profile(path), std::invalid_argument);
    std::filesystem::remove(path);
    EXPECT_THROW(load_profile(path), std::runtime_error);
    EXPECT_EQ(get_profile_info().source, "explicit");
    EXPECT_EQ(get_profile_info().path, path.string());
    EXPECT_EQ(get_profile_info().threshold_source, "manual");
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 27);

    reset_profile();
    EXPECT_EQ(get_profile_info().source, "default");
    EXPECT_TRUE(get_profile_info().path.empty());
    EXPECT_EQ(get_profile_info().threshold_source, "default");
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 65536);
    set_host_parallel_threshold_bytes(1);
    finalize();
    EXPECT_TRUE(is_finalized());
    EXPECT_THROW(initialize(), std::runtime_error);
    EXPECT_EQ(get_host_parallel_threshold_bytes(), 65536);
    EXPECT_EQ(get_profile_info().threshold_source, "default");
    EXPECT_EQ(get_profile_info().omp_threads, 0);
}
}  // namespace
}  // namespace scaluq
