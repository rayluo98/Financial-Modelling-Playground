// Compute p-variation of real-valued functions.
// Original algorithm:
//   Vygantas Butkus <Vygantas.Butkus@gmail.com>
//   Pavel Zorin-Kranich <pzorin@uni-bonn.de>
// Adapted for zero-copy pointer input, strict input validation, and portable C++17.

#include "p_metric.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <stdexcept>
#include <vector>

namespace p_var_real {

namespace {

struct pointdata {
    uint32_t prev;
    uint32_t next;
    double pvdiff;
};

using DoublyLinkedList = std::vector<pointdata>;

struct pvtemppoint {
    uint32_t it;
    double ev;
};

inline double pvar_diff(double diff, double p) {
    return std::pow(std::abs(diff), p);
}

// Find local extrema and place them in a doubly linked list.
void DetectLocalExtrema(const double* x, uint32_t n, DoublyLinkedList& links, double p) {
    uint32_t last_extremum = 0;
    int direction = 0;
    bool new_extremum = false;
    double cur_value = x[0];
    double last_value = cur_value;
    double next_value = cur_value;
    pointdata last_link{0, 0, 0.0};

    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t j = i + 1;
        if (j != n) {
            next_value = x[j];
            if (next_value > cur_value) {
                new_extremum = (direction == -1);
                direction = 1;
            } else if (next_value < cur_value) {
                new_extremum = (direction == 1);
                direction = -1;
            } else {
                new_extremum = false;
            }
        } else {
            new_extremum = true;
        }
        if (new_extremum) {
            last_link.next = i;
            links[last_extremum] = last_link;
            last_link.prev = last_extremum;
            last_link.pvdiff = pvar_diff(cur_value - last_value, p);
            last_extremum = i;
            last_value = cur_value;
        }
        cur_value = next_value;
    }
    last_link.next = n;
    links.back() = last_link;
}

// Ensure all intervals of length 3 are optimal.
void CheckShortIntervals(const double* x, uint32_t n, DoublyLinkedList& links, double p) {
    double csum = 0.0;
    uint32_t int_begin = 0;
    uint32_t int_end = 0;

    for (uint32_t dcount = 0; dcount < 3; ++dcount) {
        int_end = links[int_end].next;
        if (int_end == n) {
            return;
        }
        csum += links[int_end].pvdiff;
    }

    while (true) {
        const double fjoinval = pvar_diff(x[int_begin] - x[int_end], p);
        if (csum >= fjoinval) {
            int_end = links[int_end].next;
            if (int_end == n) {
                return;
            }
            int_begin = links[int_begin].next;
            csum -= links[int_begin].pvdiff;
            csum += links[int_end].pvdiff;
        } else {
            links[int_begin].next = int_end;
            links[int_end].prev = int_begin;
            links[int_end].pvdiff = fjoinval;
            csum = fjoinval;
            for (uint32_t dcount = 1; dcount < 3; ++dcount) {
                if (int_begin > 0) {
                    csum += links[int_begin].pvdiff;
                    int_begin = links[int_begin].prev;
                } else {
                    int_end = links[int_end].next;
                    if (int_end == n) {
                        return;
                    }
                    csum += links[int_end].pvdiff;
                }
            }
        }
    }
}

// Merge adjacent optimal intervals recursively until the full path is optimal.
void MergeIntervalsRecursively(
    const double* x,
    uint32_t n,
    DoublyLinkedList& links,
    double p,
    uint32_t lsi = 2
) {
    std::vector<pvtemppoint> av_mins, av_maxs, vb_mins, vb_maxs;

    auto merge_two = [&](uint32_t a, uint32_t v, uint32_t b) {
        if (a == v || v == b) {
            return;
        }

        av_mins.clear();
        av_maxs.clear();
        vb_mins.clear();
        vb_maxs.clear();

        double ev = 0.0;
        uint32_t prt_it = v;
        double amin = x[v];
        double amax = x[v];
        while (prt_it != a) {
            ev += links[prt_it].pvdiff;
            prt_it = links[prt_it].prev;
            if (x[prt_it] > amax) {
                amax = x[prt_it];
                av_maxs.push_back({prt_it, ev});
            } else if (x[prt_it] < amin) {
                amin = x[prt_it];
                av_mins.push_back({prt_it, ev});
            }
        }

        ev = 0.0;
        prt_it = v;
        double bmin = x[v];
        double bmax = x[v];
        while (prt_it != b) {
            prt_it = links[prt_it].next;
            ev += links[prt_it].pvdiff;
            if (x[prt_it] > bmax) {
                bmax = x[prt_it];
                vb_maxs.push_back({prt_it, ev});
            } else if (x[prt_it] < bmin) {
                bmin = x[prt_it];
                vb_mins.push_back({prt_it, ev});
            }
        }

        double takefjoin = 0.0;
        double maxbalance = 0.0;
        std::vector<pvtemppoint>::iterator tait, tbit;

        auto sbit = vb_maxs.begin();
        for (auto ait = av_mins.begin(); ait != av_mins.end(); ++ait) {
            for (auto bit = sbit; bit != vb_maxs.end(); ++bit) {
                const double fjoin = pvar_diff(x[ait->it] - x[bit->it], p);
                const double balance = fjoin - bit->ev - ait->ev;
                if (balance > maxbalance) {
                    maxbalance = balance;
                    takefjoin = fjoin;
                    tait = ait;
                    sbit = tbit = bit;
                }
            }
        }

        sbit = vb_mins.begin();
        for (auto ait = av_maxs.begin(); ait != av_maxs.end(); ++ait) {
            for (auto bit = sbit; bit != vb_mins.end(); ++bit) {
                const double fjoin = pvar_diff(x[ait->it] - x[bit->it], p);
                const double balance = fjoin - bit->ev - ait->ev;
                if (balance > maxbalance) {
                    maxbalance = balance;
                    takefjoin = fjoin;
                    tait = ait;
                    sbit = tbit = bit;
                }
            }
        }

        if (maxbalance > 0.0) {
            links[tait->it].next = tbit->it;
            links[tbit->it].prev = tait->it;
            links[tbit->it].pvdiff = takefjoin;
        }
    };

    std::list<uint32_t> iter_list;
    uint32_t it = 0;
    uint32_t count = 0;
    while (it < n) {
        if (count % lsi == 0) {
            iter_list.push_back(it);
        }
        ++count;
        it = links[it].next;
    }
    if (iter_list.empty() || iter_list.back() != n - 1) {
        iter_list.push_back(n - 1);
    }

    while (iter_list.size() > 2) {
        auto a_il = iter_list.begin();
        while (true) {
            auto v_il = a_il;
            ++v_il;
            if (v_il == iter_list.end()) {
                break;
            }
            auto b_il = v_il;
            ++b_il;
            if (b_il == iter_list.end()) {
                break;
            }
            merge_two(*a_il, *v_il, *b_il);
            a_il = iter_list.erase(v_il);
        }
    }
}

}  // namespace

double pvar(const double* x, std::size_t n, double p) {
    if (!std::isfinite(p) || p < 1.0) {
        throw std::invalid_argument("p must be finite and >= 1.0");
    }
    if (n > 0 && x == nullptr) {
        throw std::invalid_argument("input pointer must not be null");
    }
    if (n >= static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("input length exceeds uint32_t limit");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) {
            throw std::invalid_argument("input contains NaN or Inf");
        }
    }

    if (n <= 1) {
        return 0.0;
    }
    if (n == 2) {
        return pvar_diff(x[0] - x[1], p);
    }

    const uint32_t len = static_cast<uint32_t>(n);
    DoublyLinkedList links(len);
    DetectLocalExtrema(x, len, links, p);
    CheckShortIntervals(x, len, links, p);
    MergeIntervalsRecursively(x, len, links, p, 4);

    double pvalue = 0.0;
    uint32_t i = 0;
    while (i < len) {
        pvalue += links[i].pvdiff;
        i = links[i].next;
    }
    return pvalue;
}

double pvar_norm(const double* x, std::size_t n, double p) {
    const double val = pvar(x, n, p);
    return val == 0.0 ? 0.0 : std::pow(val, 1.0 / p);
}

double pvar(const NumericVector& x, double p) {
    return pvar(x.data(), x.size(), p);
}

double pvar_norm(const NumericVector& x, double p) {
    return pvar_norm(x.data(), x.size(), p);
}

}  // namespace p_var_real
