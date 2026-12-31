"""MLX port of the monotonic rational-quadratic spline used by ConvFlow."""

from __future__ import annotations

import math

import mlx.core as mx

DEFAULT_MIN_BIN_WIDTH = 1e-3
DEFAULT_MIN_BIN_HEIGHT = 1e-3
DEFAULT_MIN_DERIVATIVE = 1e-3


def searchsorted(bin_locations, inputs, eps=1e-6):
    bin_locations = bin_locations.at[..., -1].add(eps)
    return mx.sum((inputs[..., None] >= bin_locations).astype(mx.int32), axis=-1) - 1


def piecewise_rational_quadratic_transform(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    tails=None,
    tail_bound=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    if tails is None:
        return rational_quadratic_spline(
            inputs,
            unnormalized_widths,
            unnormalized_heights,
            unnormalized_derivatives,
            inverse=inverse,
            min_bin_width=min_bin_width,
            min_bin_height=min_bin_height,
            min_derivative=min_derivative,
        )
    return unconstrained_rational_quadratic_spline(
        inputs,
        unnormalized_widths,
        unnormalized_heights,
        unnormalized_derivatives,
        inverse=inverse,
        tails=tails,
        tail_bound=tail_bound,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
    )


def unconstrained_rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    tails="linear",
    tail_bound=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    outside = ~inside

    unnormalized_derivatives = mx.pad(unnormalized_derivatives, [(0, 0), (0, 0), (1, 1)])
    constant = math.log(math.exp(1 - min_derivative) - 1)
    n = unnormalized_derivatives.shape[-1]
    unnormalized_derivatives = mx.concatenate(
        [
            mx.full((*unnormalized_derivatives.shape[:-1], 1), constant),
            unnormalized_derivatives[..., 1 : n - 1],
            mx.full((*unnormalized_derivatives.shape[:-1], 1), constant),
        ],
        axis=-1,
    )

    clamped = mx.clip(inputs, -tail_bound, tail_bound)
    outputs, logabsdet = rational_quadratic_spline(
        inputs=clamped,
        unnormalized_widths=unnormalized_widths,
        unnormalized_heights=unnormalized_heights,
        unnormalized_derivatives=unnormalized_derivatives,
        inverse=inverse,
        left=-tail_bound,
        right=tail_bound,
        bottom=-tail_bound,
        top=tail_bound,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
    )
    outputs = mx.where(outside, inputs, outputs)
    logabsdet = mx.where(outside, mx.zeros_like(logabsdet), logabsdet)
    return outputs, logabsdet


def rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    left=0.0,
    right=1.0,
    bottom=0.0,
    top=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
):
    num_bins = unnormalized_widths.shape[-1]

    widths = mx.softmax(unnormalized_widths, axis=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = mx.cumsum(widths, axis=-1)
    cumwidths = mx.pad(cumwidths, [(0, 0), (0, 0), (1, 0)])
    cumwidths = (right - left) * cumwidths + left
    cumwidths = mx.concatenate(
        [
            mx.full((*cumwidths.shape[:-1], 1), left),
            cumwidths[..., 1:-1],
            mx.full((*cumwidths.shape[:-1], 1), right),
        ],
        axis=-1,
    )
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = min_derivative + mx.logaddexp(0, unnormalized_derivatives)

    heights = mx.softmax(unnormalized_heights, axis=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = mx.cumsum(heights, axis=-1)
    cumheights = mx.pad(cumheights, [(0, 0), (0, 0), (1, 0)])
    cumheights = (top - bottom) * cumheights + bottom
    cumheights = mx.concatenate(
        [
            mx.full((*cumheights.shape[:-1], 1), bottom),
            cumheights[..., 1:-1],
            mx.full((*cumheights.shape[:-1], 1), top),
        ],
        axis=-1,
    )
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    bin_idx = searchsorted(cumheights if inverse else cumwidths, inputs)[..., None]

    def gather(values):
        return mx.take_along_axis(values, bin_idx, axis=-1)[..., 0]

    input_cumwidths = gather(cumwidths)
    input_bin_widths = gather(widths)
    input_cumheights = gather(cumheights)
    delta = heights / widths
    input_delta = gather(delta)
    input_derivatives = gather(derivatives)
    input_derivatives_plus_one = gather(derivatives[..., 1:])
    input_heights = gather(heights)

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)
        discriminant = mx.maximum(b**2 - 4 * a * c, 0)
        root = (2 * c) / (-b - mx.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths
        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
        )
        derivative_numerator = input_delta**2 * (
            input_derivatives_plus_one * root**2
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root) ** 2
        )
        logabsdet = mx.log(derivative_numerator) - 2 * mx.log(denominator)
        return outputs, -logabsdet

    theta = (inputs - input_cumwidths) / input_bin_widths
    theta_one_minus_theta = theta * (1 - theta)
    numerator = input_heights * (input_delta * theta**2 + input_derivatives * theta_one_minus_theta)
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
    )
    outputs = input_cumheights + numerator / denominator
    derivative_numerator = input_delta**2 * (
        input_derivatives_plus_one * theta**2
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta) ** 2
    )
    logabsdet = mx.log(derivative_numerator) - 2 * mx.log(denominator)
    return outputs, logabsdet
