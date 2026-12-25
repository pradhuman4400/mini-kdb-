#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mkdb {

// Persistent spin-assisted worker thread pool eliminating std::thread spawn/join overhead
// (~0.6-0.8 ms per query on Windows). Safe for concurrent reads via mutex-guarded dispatch.
class ThreadPool {
public:
    static ThreadPool& instance();

    explicit ThreadPool(int num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const noexcept { return num_threads_; }

    // Execute task(tid, num_threads) across `num_tasks` workers (runs inline if num_tasks <= 1).
    void parallel_run(int num_tasks, const std::function<void(int, int)>& task);
    void shutdown(); // explicit clean join (avoids Windows DLL_PROCESS_DETACH loader-lock deadlock)

private:
    void worker_loop(int tid);

    int                          num_threads_ = 1;
    std::vector<std::thread>     workers_;
    std::mutex                   dispatch_mu_; // serializes concurrent parallel_run callers
    std::mutex                   cv_mu_;
    std::condition_variable      cv_start_;
    std::condition_variable      cv_done_;
    std::function<void(int,int)> active_task_;
    int                          active_workers_ = 0;
    uint64_t                     generation_ = 0;
    std::atomic<int>             remaining_{0};
    bool                         stop_ = false;
};

} // namespace mkdb
