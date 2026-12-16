# 1D Convolution

A **1D convolution** applies the same small set of weights to successive sections of a sequence. Each section is called a window, and the weights form a filter. Each output is a dot product between one window and the filter.

## How a filter measures change

For the signal $[2,5,4,8,7]$, the filter $[-1,0,1]$ measures the change from the first value in a window to the last. The middle value has weight zero.

$$
(-1)\cdot 2+0\cdot 5+1\cdot 4=2
$$

A **stride** of one moves the window forward by one position each time.

| Start index | Window | Output |
| --- | --- | --- |
| 0 | 2, 5, 4 | 4 − 2 = 2 |
| 1 | 5, 4, 8 | 8 − 5 = 3 |
| 2 | 4, 8, 7 | 7 − 4 = 3 |

The weights stay in their original order. This operation is called **cross-correlation** in signal processing. Deep learning libraries commonly call it convolution. Reversing this filter would reverse the sign of every result.

## Where the windows stop

This problem uses **valid** convolution with no padding, so every window must fit entirely inside the signal. A window starting at index three would have only two values available, so the last valid start is index two.

For a signal of length $N$ and a filter of length $k$, the valid starts run from zero through $N-k$. Counting both endpoints gives $N-k+1$ outputs. A filter as long as the signal fits exactly once.

## How neighboring threads use the signal

The word **kernel** has two meanings here. The filter is a kernel of weights, while the CUDA kernel is the function that runs on the GPU.

In the starter code, neighboring threads work on neighboring output positions. The first two windows both read the values at indices one and two. Each thread uses those values with different weights and writes to its own output position, so neither thread needs the other thread's result.