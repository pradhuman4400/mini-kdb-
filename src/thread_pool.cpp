#include "mkdb/thread_pool.hpp"

namespace mkdb {

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool(0);
    return pool;
}

ThreadPool::ThreadPool(int num_threads) {
    if (num_threads <= 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        num_threads = std::max(1, hw);
    }
    num_threads_ = num_threads;
    // Main thread executes worker 0; spawn (num_threads - 1) persistent background threads.
    workers_.reserve(static_cast<size_t>(std::max(0, num_threads_ - 1)));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
}

ThreadPool::~ThreadPool() {
    shutdown();
}

void ThreadPool::shutdown() {
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        if (stop_) return;
        stop_ = true;
        ++generation_;
    }
    cv_start_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void ThreadPool::worker_loop(int tid) {
    uint64_t seen_gen = 0;
    while (true) {
        int total = 0;
        std::function<void(int, int)> fn;
        {
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            if (tid >= active_workers_) continue;
            total = active_workers_;
            fn = active_task_;
        }
        fn(tid, total);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(cv_mu_);
            cv_done_.notify_one();
        }
    }
}

void ThreadPool::parallel_run(int num_tasks, const std::function<void(int, int)>& task) {
    int nt = std::min(num_tasks, num_threads_);
    if (nt <= 1) {
        task(0, 1);
        return;
    }
    std::lock_guard<std::mutex> dlock(dispatch_mu_);
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        active_task_ = task;
        active_workers_ = nt;
        remaining_.store(nt - 1, std::memory_order_release);
        ++generation_;
    }
    cv_start_.notify_all();
    // Main thread executes slice 0 immediately (avoids waking an extra thread)
    task(0, nt);
    if (remaining_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(cv_mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
    }
    active_task_ = nullptr;
}

} // namespace mkdb
