# 2D Convolution

A **2D convolution** applies a filter to small rectangular regions of an image. Each region produces one number that measures how strongly the image matches the pattern in the filter. The same weights apply at every position, so a pattern can be detected anywhere it fits.

## Detecting a change in brightness

In a grayscale image, larger values represent brighter pixels. The filter below compares the right column of a patch with its left column.

$$
I=\begin{bmatrix}1&4&4&2\\2&5&5&1\\3&3&6&2\end{bmatrix}
\qquad
K=\begin{bmatrix}-1&1\\-1&1\end{bmatrix}
$$

The top-left patch contains two rows. In the first, brightness increases from 1 to 4. In the second, it increases from 2 to 5. Both changes contribute to the same output.

$$
(4-1)+(5-2)=6
$$

Moving one column to the right gives two identical columns, so the response is zero. In the last patch of the top row, brightness decreases and the response is negative.

## How the filter moves

A stride of one allows two vertical positions and three horizontal positions for this filter. With no padding, every patch must fit inside the image. The six responses form a smaller image.

$$
Y=\begin{bmatrix}6&0&-6\\3&3&-8\end{bmatrix}
$$

The filter keeps its original orientation throughout. This convention is called **cross-correlation**. Flipping this particular filter would reverse the signs and change which direction of brightness change gives a positive response.

## Why the row widths differ

The image, filter and output are stored one row after another in memory. Moving down one row at the same column skips four entries in the image, two in the filter and three in the output.

The starter uses blocks of $16\times16$ threads. Neighboring output positions share some input pixels, but each has its own weighted sum. Two threads can read the same pixel and give it opposite weights because it lies on different sides of their patches.