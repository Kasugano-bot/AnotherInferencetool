#pragma once

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <mutex>
#include <vector>

namespace ait::server {

// The accept loop also waits for the next request on completed chat connections.
// Inference workers only append sockets. No HTTP worker is reserved while idle.
class IdleConnections {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr size_t kCapacity = 128;

  explicit IdleConnections(Clock::duration ttl = std::chrono::seconds(15)) : ttl_(ttl) {
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, wake_) != 0) wake_[0] = wake_[1] = -1;
    sockets_.reserve(kCapacity);
  }
  IdleConnections(const IdleConnections&) = delete;
  IdleConnections& operator=(const IdleConnections&) = delete;
  ~IdleConnections() {
    for (const auto& s : sockets_) ::close(s.fd);
    if (enabled()) {
      ::close(wake_[0]);
      ::close(wake_[1]);
    }
  }
  bool enabled() const { return wake_[0] >= 0; }

  // Consumes fd, even when the pool is full or unavailable.
  void park(int fd) {
    std::lock_guard lock(mu_);
    if (!enabled() || sockets_.size() == kCapacity) {
      ::close(fd);
      return;
    }
    sockets_.push_back({fd, Clock::now() + ttl_});
    // A full wake socket already implies a pending wakeup.
    (void)::send(wake_[1], "x", 1, MSG_DONTWAIT);
  }

  // Single consumer. Returns true when accept() can run. FDs moved to ready
  // must go through the same parser and request checks as new connections.
  bool wait(int listener, std::vector<int>& ready, int timeout_ms = 500) {
    std::array<pollfd, kCapacity + 2> fds;
    fds[0] = {listener, POLLIN, 0};
    fds[1] = {wake_[0], POLLIN, 0};
    size_t n;
    {
      std::lock_guard lock(mu_);
      n = sockets_.size();
      for (size_t i = 0; i < n; ++i) fds[i + 2] = {sockets_[i].fd, POLLIN, 0};
    }
    if (::poll(fds.data(), n + 2, timeout_ms) < 0) return false;
    if (fds[1].revents & POLLIN) {
      char buf[kCapacity];
      (void)::recv(wake_[0], buf, sizeof(buf), MSG_DONTWAIT);
    }
    const auto now = Clock::now();
    std::lock_guard lock(mu_);
    // Descending removal keeps snapshot indices valid even if workers appended
    // new connections during poll().
    for (size_t i = n; i-- > 0;) {
      const auto& socket = sockets_[i];
      const auto events = fds[i + 2].revents;
      if (!events && socket.expires > now) continue;
      if ((events & POLLIN) && !(events & (POLLERR | POLLHUP | POLLNVAL))) {
        char byte;
        if (::recv(socket.fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 1) {
          ready.push_back(socket.fd);
        } else {
          ::close(socket.fd);
        }
      } else {
        ::close(socket.fd);
      }
      sockets_[i] = sockets_.back();
      sockets_.pop_back();
    }
    return fds[0].revents & POLLIN;
  }

 private:
  struct Entry {
    int fd;
    Clock::time_point expires;
  };
  std::mutex mu_;
  const Clock::duration ttl_;
  int wake_[2]{-1, -1};
  std::vector<Entry> sockets_;
};

}  // namespace ait::server
