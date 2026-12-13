// SPDX-License-Identifier: MIT
// Website: https://opmind.chat
// Twitter: https://x.com/opmindchat
pragma solidity ^0.8.24;
import "./Common.sol";

contract Llama2Tokenizer is Common {
    int256 constant NO_MERGE = type(int256).min;
    address public immutable T;
    uint256 public immutable SIZE;

    uint256 public immutable VOCAB;
    uint256 immutable SCORES;
    uint256 immutable SORTED;
    uint256 immutable PIECES;

    constructor(address tokIndex, uint256 size, uint256 vocab) {
        T = tokIndex;
        SIZE = size;
        VOCAB = vocab;
        SCORES = (vocab + 1) * 4;
        SORTED = (vocab + 1) * 4 + vocab * 4;
        PIECES = (vocab + 1) * 4 + vocab * 6;
    }

    function encode(string calldata text) external view returns (uint16[] memory ids) {
        bytes calldata s = bytes(text);
        require(s.length <= 100, "prompt too long");
        uint256 tb = _load(T, 0, SIZE);
        uint256 buf = _alloc(64);
        uint256[] memory a = new uint256[](s.length + 2);
        uint256 n = 0;
        a[n++] = 1;
        if (s.length > 0) {
            assembly ("memory-safe") { mstore8(buf, 0x20) }
            int256 sp = _lookup(tb, buf, 1);
            require(sp >= 0, "space");
            a[n++] = uint256(sp);
        }
        uint256 i = 0;
        while (i < s.length) {
            uint8 c = uint8(s[i]);
            uint256 L = c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            if (i + L > s.length) L = s.length - i;
            assembly ("memory-safe") { calldatacopy(buf, add(s.offset, i), L) }
            int256 id = _lookup(tb, buf, L);
            if (id >= 0) a[n++] = uint256(id);
            else for (uint256 j = 0; j < L; j++) a[n++] = uint256(uint8(s[i + j])) + 3;
            i += L;
        }
        int256[] memory ps = new int256[](n);
        uint256[] memory pid = new uint256[](n);
        for (uint256 k = 1; k + 1 < n; k++) (ps[k], pid[k]) = _pair(tb, buf, a[k], a[k + 1]);
        while (true) {
            int256 best = NO_MERGE;
            uint256 bestIdx = 0;
            for (uint256 k = 1; k + 1 < n; k++) if (ps[k] > best) { best = ps[k]; bestIdx = k; }
            if (best == NO_MERGE) break;
            a[bestIdx] = pid[bestIdx];
            for (uint256 k = bestIdx + 1; k + 1 < n; k++) { a[k] = a[k + 1]; ps[k] = ps[k + 1]; pid[k] = pid[k + 1]; }
            n--;
            if (bestIdx > 1) (ps[bestIdx - 1], pid[bestIdx - 1]) = _pair(tb, buf, a[bestIdx - 1], a[bestIdx]);
            if (bestIdx + 1 < n) (ps[bestIdx], pid[bestIdx]) = _pair(tb, buf, a[bestIdx], a[bestIdx + 1]);
            else ps[bestIdx] = NO_MERGE;
        }
        ids = new uint16[](n);
        for (uint256 k = 0; k < n; k++) ids[k] = uint16(a[k]);
    }

    function decode(uint256 prev, uint256 id) public view returns (bytes memory b) {
        if (id >= 3 && id < 259) return abi.encodePacked(bytes1(uint8(id - 3)));
        uint256 o = _load(T, id * 4, 8);
        uint256 o0 = _u32(o);
        uint256 len = _u32(o + 4) - o0;
        b = new bytes(len);
        uint256 dst;
        assembly ("memory-safe") { dst := add(b, 32) }
        _fetch(T, PIECES + o0, len, dst);
        if (prev == 1 && len > 0 && b[0] == 0x20) {
            assembly ("memory-safe") { mstore(b, sub(len, 1)) mcopy(add(b, 32), add(b, 33), sub(len, 1)) }
        }
    }

    function _pair(uint256 tb, uint256 buf, uint256 ia, uint256 ib) internal view returns (int256 sc, uint256 id) {
        (uint256 pa, uint256 la) = _piece(tb, ia);
        (uint256 pb, uint256 lb) = _piece(tb, ib);
        if (la + lb > 64) return (NO_MERGE, 0);
        assembly ("memory-safe") { mcopy(buf, pa, la) mcopy(add(buf, la), pb, lb) }
        int256 r = _lookup(tb, buf, la + lb);
        if (r < 0) return (NO_MERGE, 0);
        id = uint256(r);
        sc = _ri32(tb + SCORES + id * 4);
    }

    function _piece(uint256 tb, uint256 id) internal view returns (uint256 p, uint256 len) {
        uint256 o0 = _u32(tb + id * 4);
        len = _u32(tb + (id + 1) * 4) - o0;
        p = tb + PIECES + o0;
    }

    function _lookup(uint256 tb, uint256 p, uint256 len) internal view returns (int256) {
        uint256 lo = 0; uint256 hi = VOCAB;
        while (lo < hi) {
            uint256 mid = (lo + hi) / 2;
            uint256 id = _u16(tb + SORTED + mid * 2);
            (uint256 pp, uint256 pl) = _piece(tb, id);
            int256 c = _cmp(p, len, pp, pl);
            if (c == 0) return int256(id);
            if (c < 0) hi = mid; else lo = mid + 1;
        }
        return -1;
    }

    function _cmp(uint256 a, uint256 la, uint256 b, uint256 lb) internal pure returns (int256) {
        uint256 m = la < lb ? la : lb;
        for (uint256 i = 0; i < m; i++) {
            uint256 x; uint256 y;
            assembly ("memory-safe") { x := byte(0, mload(add(a, i))) y := byte(0, mload(add(b, i))) }
            if (x != y) return x < y ? int256(-1) : int256(1);
        }
        if (la == lb) return 0;
        return la < lb ? int256(-1) : int256(1);
    }
}
