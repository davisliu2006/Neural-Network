#pragma once

#include <cassert>
#include <cmath>

#include "../lin_alg/matrix.hpp"
#include "../lin_alg/vector.hpp"
#include "base.hpp"

namespace neural {
    using namespace lin_alg;

    enum class activation_t {
        RELU,
        SIGMOID
    };

    enum class loss_t {
        MSE,
        CROSS_ENTROPY
    };

    template <class type>
    using activation_f = function<void, vmatrix_t<type>&, const vmatrix_t<type>&>;

    // ACTIVATION FUNCTIONS

    template <class type>
    inline type relu(type x) {
        return std::max(type(0), x);
    }
    template <class type>
    inline type relu_d(type x) {
        return x > 0? type(1) : type(0);
    }
    template <class type>
    inline void assign_relu(vmatrix_t<type>& dst, const vmatrix_t<type>& x) {
        assert(dst.nr() == x.nr() && dst.nc() == x.nc());
        #pragma omp simd
        for (int i = 0; i < dst.raw_size(); i++) {
            dst.raw_at(i) = relu(x.raw_at(i));
        }
    }
    template <class type>
    inline void assign_relu_d(vmatrix_t<type>& dst, const vmatrix_t<type>& x) {
        assert(dst.nr() == x.nr() && dst.nc() == x.nc());
        #pragma omp simd
        for (int i = 0; i < dst.raw_size(); i++) {
            dst.raw_at(i) = relu_d(x.raw_at(i));
        }
    }

    template <class type>
    inline type sigmoid(type x) {
        return 1/(1 + std::exp(double(-x)));
    }
    template <class type>
    inline type sigmoid_d(type x) {
        double enx = std::exp(double(-x));
        return enx / sq(1+enx);
    }
    template <class type>
    inline void assign_sigmoid(vmatrix_t<type>& dst, const vmatrix_t<type>& x) {
        assert(dst.nr() == x.nr() && dst.nc() == x.nc());
        for (int i = 0; i < dst.raw_size(); i++) {
            dst.raw_at(i) = sigmoid(x.raw_at(i));
        }
    }
    template <class type>
    inline void assign_sigmoid_d(vmatrix_t<type>& dst, const vmatrix_t<type>& x) {
        assert(dst.nr() == x.nr() && dst.nc() == x.nc());
        for (int i = 0; i < dst.raw_size(); i++) {
            dst.raw_at(i) = sigmoid_d(x.raw_at(i));
        }
    }

    // LOSS FUNCTIONS

    /**
     * Binary cross-entropy of independent logits `z` against targets in [0, 1].
     */
    template <class type>
    inline type binary_cross_entropy(const vvect_t<type>& z, const vvect_t<type>& y) {
        assert(z.size() > 0 && z.size() == y.size());
        type e = 0;
        for (int i = 0; i < z.size(); i++) {
            type zi = z[i];
            e += std::max(zi, type(0)) - y[i]*zi + std::log(
                type(1) + std::exp(-std::abs(zi))
            );
        }
        return e;
    }
    template <class type>
    inline type binary_cross_entropy(const vmatrix_t<type>& z, const vmatrix_t<type>& y) {
        assert(z.raw_size() > 0 && z.nr() == y.nr() && z.nc() == y.nc());
        type e = 0;
        for (int i = 0; i < z.raw_size(); i++) {
            type zi = z.raw_at(i);
            e += std::max(zi, type(0)) - y.raw_at(i)*zi + std::log(
                type(1) + std::exp(-std::abs(zi))
            );
        }
        return e;
    }

    template <class type>
    inline activation_f<type> get_activation(activation_t act) {
        switch (act) {
            case activation_t::RELU: {return assign_relu<type>;}
            case activation_t::SIGMOID: {return assign_sigmoid<type>;}
        }
    }
    template <class type>
    inline activation_f<type> get_activation_d(activation_t act) {
        switch (act) {
            case activation_t::RELU: {return assign_relu_d<type>;}
            case activation_t::SIGMOID: {return assign_sigmoid_d<type>;}
        }
    }
}