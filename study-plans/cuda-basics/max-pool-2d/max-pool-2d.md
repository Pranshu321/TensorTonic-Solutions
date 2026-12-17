# 2D Max Pooling

**Max pooling** keeps the largest value in each rectangular window of a feature map. When a feature produces a strong response at one location, pooling can preserve that response while reducing the number of positions passed to the next layer.

## What a window keeps

The feature map below has two rows and five columns. A $2\times2$ window covers both rows and two neighboring columns.

$$
X=\begin{bmatrix}-4&-2&3&1&9\\-7&-6&8&5&2\end{bmatrix}
$$

The first window contains only negative values. Its largest entry is $-2$. A result of zero would introduce a value that never appeared in that window.

Pooling also discards the location of the maximum within the window. Moving the 8 up one row by swapping it with the 3 would leave the maximum of every window covering both rows unchanged.

## How stride changes the result

The **stride** is the distance between consecutive window starts. Keeping the same window and varying only the horizontal stride gives two different outputs.

| Stride | Starting columns | Output values |
| --- | --- | --- |
| 1 | 0, 1, 2, 3 | −2, 8, 8, 9 |
| 2 | 0, 2 | −2, 8 |

With stride one, the 8 appears twice because two windows overlap at its column. With stride two, the last column falls outside every complete window, so even the largest value in the image disappears.

## Counting complete windows

For width $W$, window width $k$ and horizontal stride $s$, the number of output columns is

$$
\left\lfloor\frac{W-k}{s}\right\rfloor+1
$$

The floor rounds down because a partial window cannot contribute an output here. The extra one counts the window starting at column zero.

Height follows the same rule with its own window size and stride. Neighboring CUDA threads can read overlapping windows independently because each writes a separate maximum.