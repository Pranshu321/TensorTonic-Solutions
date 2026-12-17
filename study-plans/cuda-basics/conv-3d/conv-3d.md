# 3D Convolution

A **3D convolution** measures a pattern across depth, height and width. In a grayscale video, each depth slice can represent one frame. A filter spanning two frames can respond to a change over time even when each frame looks uniform on its own.

## How two slices contribute to one output

Consider a small region in two consecutive frames. The first frame contains a bright spot in the lower right. In the second frame, the same spot has grown brighter.

$$
I_0=\begin{bmatrix}1&1\\1&3\end{bmatrix}
\qquad
I_1=\begin{bmatrix}1&1\\1&7\end{bmatrix}
$$

A filter of shape $2\times2\times2$ has two slices of weights. The first gives every pixel weight $-1$ and the second gives every pixel weight $1$.

| Frame | Sum of pixels | Weighted contribution |
| --- | --- | --- |
| First | 6 | −6 |
| Second | 10 | 10 |

Together they produce one response of $-6+10=4$. A region that stayed unchanged would give zero. The response measures the total change, so an increase in one pixel could also cancel an equal decrease in another.

The filter slices stay in their given order. Exchanging them would change this response from positive to negative.

## How depth affects the output shape

With three frames, a filter two frames deep fits over frames zero and one, then over frames one and two. The middle frame participates in both windows with different weights.

The same counting rule applies separately to height and width. With stride one and no padding, an input of shape $3\times4\times5$ and a filter of shape $2\times2\times2$ produce an output of shape $2\times3\times4$.

A filter with depth one sees each frame independently. A filter spanning all three frames produces a single output slice.

## How a volume fits in memory

Values along the width are adjacent. A row in the example input contains five values, and a complete slice contains twenty. Moving to the same pixel in the next frame therefore advances twenty positions in memory.

The output has four values per row and twelve per slice. Using the input slice size to locate an output would skip eight extra positions at every depth step.

The starter groups threads into $8\times8\times8$ blocks. The three block dimensions describe output positions. The filter dimensions describe the region of input that contributes to each of those positions.