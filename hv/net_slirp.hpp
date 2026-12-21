// Optional user-mode networking backend for the GPUVM virtio-net device,
// implemented on top of libslirp (the same stack QEMU uses for "-net user").
// Build with -DGPUVM_HAVE_SLIRP -I<slirp include dir> and link libslirp.
#pragma once

#ifdef GPUVM_HAVE_SLIRP

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include <slirp/libslirp.h>

#include "machine.hpp"

namespace gpuvm {

class SlirpBackend : public NetBackend {
 public:
  SlirpBackend(Machine* m, const char* hostname = "gpuvm") : m_(m) {
    mac_[0] = 0x52; mac_[1] = 0x54; mac_[2] = 0x00;
    mac_[3] = 0x12; mac_[4] = 0x34; mac_[5] = 0x56;
    hostname_ = hostname ? hostname : "gpuvm";

    t0_ = Clock::now();
    debug_ = std::getenv("GPUVM_DEBUG_NET") != nullptr;

    SlirpCb cb = {};
    cb.send_packet = &SlirpBackend::cb_send_packet;
    cb.guest_error = &SlirpBackend::cb_guest_error;
    cb.clock_get_ns = &SlirpBackend::cb_clock_get_ns;
    cb.timer_new = &SlirpBackend::cb_timer_new;
    cb.timer_free = &SlirpBackend::cb_timer_free;
    cb.timer_mod = &SlirpBackend::cb_timer_mod;
    cb.register_poll_fd = &SlirpBackend::cb_register_poll_fd;
    cb.unregister_poll_fd = &SlirpBackend::cb_unregister_poll_fd;
    cb.notify = &SlirpBackend::cb_notify;
    cb_ = cb;

    SlirpConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.version = SLIRP_CONFIG_VERSION_MAX;
    cfg.restricted = 0;
    cfg.in_enabled = true;
    ::inet_pton(AF_INET, "10.0.2.0", &cfg.vnetwork);
    ::inet_pton(AF_INET, "255.255.255.0", &cfg.vnetmask);
    ::inet_pton(AF_INET, "10.0.2.2", &cfg.vhost);
    cfg.in6_enabled = false;
    cfg.vhostname = hostname_.c_str();
    cfg.vdhcp_start = cfg.vnetwork;
    cfg.vdhcp_start.s_addr = htonl((10u << 24) | (0u << 16) | (2u << 8) | 15u);
    cfg.vnameserver = cfg.vnetwork;
    cfg.vnameserver.s_addr = htonl((10u << 24) | (0u << 16) | (2u << 8) | 3u);
    cfg.vdnssearch = nullptr;
    cfg.vdomainname = nullptr;
    cfg.if_mtu = 1500;
    cfg.if_mru = 1500;
    cfg.disable_host_loopback = false;
    cfg.enable_emu = false;

    slirp_ = slirp_new(&cfg, &cb_, this);
    if (!slirp_) {
      std::fprintf(stderr, "gpuvm: failed to initialize libslirp\n");
    }
    if (m_) m_->net = this;
  }

  ~SlirpBackend() override {
    if (slirp_) slirp_cleanup(slirp_);
    for (Timer* t : timers_) delete t;
    if (m_ && m_->net == this) m_->net = nullptr;
  }

  bool ok() const { return slirp_ != nullptr; }
  const uint8_t* mac() const { return mac_; }
  bool debug_ = false;

  // Guest -> host direction (called from the virtio-net TX queue).
  void send(const uint8_t* pkt, size_t len) override {
    if (!slirp_ || !pkt || len == 0) return;
    if (debug_) {
      std::fprintf(stderr, "net: tx len=%zu", len);
      for (size_t i = 0; i < len && i < 14; ++i) std::fprintf(stderr, " %02x", pkt[i]);
      std::fprintf(stderr, "\n");
    }
    slirp_input(slirp_, pkt, (int)len);
  }

  // Called when the guest posts new RX buffers so any queued frames can be
  // delivered immediately.
  void kick_rx() override { flush_pending(); }

  // Drive host sockets, timers and pending RX frames. Non-blocking.
  void tick() {
    if (!slirp_) return;
    poll_fds_.clear();
    uint32_t timeout = 0;
    slirp_pollfds_fill(slirp_, &timeout, &SlirpBackend::cb_add_poll, this);
    if (!poll_fds_.empty()) {
      std::vector<struct pollfd> pfds(poll_fds_.size());
      for (size_t i = 0; i < pfds.size(); ++i) {
        pfds[i].fd = poll_fds_[i].fd;
        short ev = 0;
        if (poll_fds_[i].events & SLIRP_POLL_IN) ev |= POLLIN;
        if (poll_fds_[i].events & SLIRP_POLL_OUT) ev |= POLLOUT;
        if (poll_fds_[i].events & SLIRP_POLL_PRI) ev |= POLLPRI;
        pfds[i].events = ev;
        pfds[i].revents = 0;
      }
      revents_.assign(pfds.size(), 0);
      int rc = ::poll(pfds.data(), pfds.size(), 0);
      if (rc > 0) {
        for (size_t i = 0; i < pfds.size(); ++i) {
          short r = pfds[i].revents;
          int out = 0;
          if (r & POLLIN) out |= SLIRP_POLL_IN;
          if (r & POLLOUT) out |= SLIRP_POLL_OUT;
          if (r & POLLPRI) out |= SLIRP_POLL_PRI;
          if (r & POLLERR) out |= SLIRP_POLL_ERR;
          if (r & POLLHUP) out |= SLIRP_POLL_HUP;
          if (r & POLLNVAL) out |= SLIRP_POLL_ERR;
          revents_[i] = out;
        }
      } else if (rc < 0) {
        revents_.assign(pfds.size(), SLIRP_POLL_ERR);
      }
      slirp_pollfds_poll(slirp_, rc < 0 ? 1 : 0, &SlirpBackend::cb_get_revents, this);
    } else {
      revents_.clear();
      slirp_pollfds_poll(slirp_, 0, &SlirpBackend::cb_get_revents, this);
    }
    run_timers();
    flush_pending();
  }

  // Register a host TCP/UDP forward (host_port -> guest_ip:guest_port).
  bool add_hostfwd(bool udp, const char* host_addr, int host_port,
                   const char* guest_addr, int guest_port) {
    if (!slirp_) return false;
    struct in_addr ha, ga;
    ::inet_pton(AF_INET, host_addr, &ha);
    ::inet_pton(AF_INET, guest_addr, &ga);
    return slirp_add_hostfwd(slirp_, udp ? 1 : 0, ha, host_port, ga, guest_port) == 0;
  }

 private:
  struct Timer {
    int64_t expire_ms = 0;
    SlirpTimerCb cb = nullptr;
    void* opaque = nullptr;
    bool active = false;
  };
  struct PollFd {
    int fd = -1;
    int events = 0;
  };

  static SlirpBackend* self(void* opaque) { return static_cast<SlirpBackend*>(opaque); }

  static ssize_t cb_send_packet(const void* buf, size_t len, void* opaque) {
    SlirpBackend* b = self(opaque);
    if (!b->m_ || len == 0) return (ssize_t)len;
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    bool delivered = b->m_->net_receive(p, len);
    if (!delivered) {
      // Guest has no RX buffer available right now; keep the frame queued.
      if (b->pending_.size() < 256) {
        b->pending_.emplace_back(p, p + len);
      }
    }
    if (b->debug_) {
      std::fprintf(stderr, "net: rx len=%zu delivered=%d queued=%zu", len,
                   delivered ? 1 : 0, b->pending_.size());
      for (size_t i = 0; i < len && i < 14; ++i) std::fprintf(stderr, " %02x", p[i]);
      std::fprintf(stderr, "\n");
    }
    return (ssize_t)len;
  }

  static void cb_guest_error(const char* msg, void* opaque) {
    (void)opaque;
    if (msg) std::fprintf(stderr, "slirp: %s\n", msg);
  }

  static int64_t cb_clock_get_ns(void* opaque) {
    SlirpBackend* b = self(opaque);
    auto d = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - b->t0_);
    return (int64_t)d.count();
  }

  static void* cb_timer_new(SlirpTimerCb cb, void* cb_opaque, void* opaque) {
    SlirpBackend* b = self(opaque);
    Timer* t = new Timer();
    t->cb = cb;
    t->opaque = cb_opaque;
    b->timers_.push_back(t);
    return t;
  }

  static void cb_timer_free(void* timer, void* opaque) {
    SlirpBackend* b = self(opaque);
    Timer* t = static_cast<Timer*>(timer);
    if (!t) return;
    b->timers_.erase(std::remove(b->timers_.begin(), b->timers_.end(), t),
                     b->timers_.end());
    delete t;
  }

  static void cb_timer_mod(void* timer, int64_t expire_time, void* opaque) {
    (void)opaque;
    Timer* t = static_cast<Timer*>(timer);
    if (!t) return;
    t->expire_ms = expire_time;
    t->active = true;
  }

  static void cb_register_poll_fd(int fd, void* opaque) {
    (void)opaque;
    (void)fd;
  }
  static void cb_unregister_poll_fd(int fd, void* opaque) {
    (void)opaque;
    (void)fd;
  }
  static void cb_notify(void* opaque) { (void)opaque; }

  static int cb_add_poll(int fd, int events, void* opaque) {
    SlirpBackend* b = self(opaque);
    PollFd p;
    p.fd = fd;
    p.events = events;
    b->poll_fds_.push_back(p);
    return (int)b->poll_fds_.size() - 1;
  }

  static int cb_get_revents(int idx, void* opaque) {
    SlirpBackend* b = self(opaque);
    if (idx < 0 || (size_t)idx >= b->revents_.size()) return 0;
    return b->revents_[idx];
  }

  void run_timers() {
    auto d = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0_);
    int64_t now_ms = (int64_t)d.count();
    std::vector<Timer*> due;
    for (Timer* t : timers_) {
      if (t && t->active && t->expire_ms <= now_ms) due.push_back(t);
    }
    for (Timer* t : due) {
      // The callback may free or modify timers; only call if still alive.
      if (std::find(timers_.begin(), timers_.end(), t) == timers_.end()) continue;
      t->active = false;
      if (t->cb) t->cb(t->opaque);
    }
  }

  void flush_pending() {
    if (!m_) {
      pending_.clear();
      return;
    }
    while (!pending_.empty()) {
      if (!m_->net_receive(pending_.front().data(), pending_.front().size())) break;
      pending_.pop_front();
    }
  }

  using Clock = std::chrono::steady_clock;
  Machine* m_ = nullptr;
  Slirp* slirp_ = nullptr;
  SlirpCb cb_ = {};
  Clock::time_point t0_;
  std::string hostname_;
  uint8_t mac_[6] = {0, 0, 0, 0, 0, 0};
  std::vector<Timer*> timers_;
  std::vector<PollFd> poll_fds_;
  std::vector<int> revents_;
  std::deque<std::vector<uint8_t>> pending_;
};

}  // namespace gpuvm

#endif  // GPUVM_HAVE_SLIRP
