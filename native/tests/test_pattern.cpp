#include "pattern.hpp"
#include <cassert>
using voltroll::Pattern;
int main() {
    int p[] = {0, 2, 3, 5};
    int i[] = {2, 0, 0, 2, 1};
    double a[] = {1, 2, 3, 4, 5};
    Pattern pat(3, 5, p, i);
    pat.update(a);
    assert((pat.rows == std::vector<int>{0, 2, 3, 5}));
    assert((pat.cols == std::vector<int>{0, 1, 2, 0, 2}));
    assert((pat.values == std::vector<double>{2, 3, 5, 1, 4}));
    a[4] = -3;
    assert(pat.same(3, 5, p, i));
    pat.update(a);
    assert(pat.values[2] == -3);
    i[0] = 0;
    assert(!pat.same(3, 5, p, i));
    try {
        Pattern duplicate(3, 5, p, i);
        return 1;
    } catch (const std::invalid_argument &) {}
    i[0] = -1;
    try {
        Pattern invalid(3, 5, p, i);
        return 1;
    } catch (const std::invalid_argument &) {}
}
