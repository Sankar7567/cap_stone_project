# Algorithms and complexity notes

Binary search works on a sorted sequence and repeatedly halves the candidate interval. Its time complexity is O(log n). An iterative implementation uses O(1) auxiliary space; a recursive implementation adds O(log n) call-stack space.

For inclusive bounds, use `while left <= right`, calculate `mid = left + (right - left) // 2`, then advance with `left = mid + 1` or `right = mid - 1`. For a half-open interval `[left, right)`, use `while left < right` and maintain that interval convention consistently. Updating `left = mid` in the inclusive version can fail to make progress when two candidates remain.

Two nested loops over n items often imply O(n²) time. A loop that halves its input often implies O(log n). Auxiliary space counts additional containers and recursion stack frames, not just the input.
