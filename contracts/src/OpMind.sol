// SPDX-License-Identifier: MIT
// Website: https://opmind.chat
// Twitter: https://x.com/opmindchat
pragma solidity ^0.8.24;
import "./ConfigOpMind.sol";

interface ITokenizer {
    function encode(string calldata text) external view returns (uint16[] memory);
    function decode(uint256 prev, uint256 id) external view returns (bytes memory);
}

contract OpMind is ConfigOpMind {
    uint256 internal constant CH = 24575;
    int256 internal constant ONE = 1 << 16;
    int256 internal constant EPS = 42950;

    uint256 internal constant KVL = 432;
    uint256 public constant KV_ROW = 1296;
    uint256 internal constant WBUF = 65536;
    uint256 internal constant TOKEN_GAS = 21482880;
    uint256 internal constant ASK_GAS = 15762560;
    uint256 internal constant KR = 4;
    uint256 internal constant KRD = 4;
    uint256 internal constant KRH = 2;
    uint256 internal constant LBATCH = 256;

    uint256 internal constant A_X = 0;
    uint256 internal constant A_XB = 6144;
    uint256 internal constant A_XB2 = 12288;
    uint256 internal constant A_Q = 18432;
    uint256 internal constant A_K = 24576;
    uint256 internal constant A_V = 30720;
    uint256 internal constant A_HB = 36864;
    uint256 internal constant A_HB2 = 53248;
    uint256 internal constant A_XQ = 69632;
    uint256 internal constant A_KC = 88320;
    uint256 internal constant A_KVB = 88352;
    uint256 internal constant A_KVC = 88384;
    uint256 internal constant A_QI = 88416;
    uint256 internal constant A_ATT = 89568;
    uint256 internal constant A_LOGT = 97760;
    uint256 internal constant A_LOGITS = 105952;
    uint256 internal constant A_WBUF = 114144;
    uint256 internal constant A_ADDRS = 179680;
    uint256 internal constant ARENA = 182444;

    address public immutable W;
    address public immutable TOK;

    constructor(address weightsIndex, address tokenizer) {
        W = weightsIndex;
        TOK = tokenizer;
    }

    function ask(string calldata prompt, uint256 maxTokens) external view returns (string memory) {
        return askWith(prompt, maxTokens, 0, 0);
    }

    function askWith(string calldata prompt, uint256 maxTokens, uint256 tempQ16, uint256 seed)
        public
        view
        returns (string memory)
    {
        require(maxTokens > 0, "args");
        uint16[] memory ids = ITokenizer(TOK).encode(string.concat(prompt, "\n"));
        if (maxTokens > SEQ + 1 - ids.length) maxTokens = SEQ + 1 - ids.length;
        uint256 base = _arena();
        _initKV(base, ids.length + maxTokens - 1);
        (, bytes memory text,) = _loop(base, ids, 0, maxTokens, tempQ16, seed, ASK_GAS);
        if (text.length > 0 && text[0] == 0x20) {
            assembly ("memory-safe") { let n := sub(mload(text), 1) mcopy(add(text, 32), add(text, 33), n) mstore(text, n) }
        }
        return string(text);
    }

    function generate(uint16[] calldata feed, uint256 pos0, bytes calldata kv, uint256 nGen, uint256 tempQ16, uint256 seed)
        external
        view
        returns (uint16[] memory tokens, bytes memory text, bytes memory kvNew)
    {
        require(feed.length > 0, "args");
        require(kv.length == pos0 * KV_ROW, "kv");
        uint256 steps = nGen == 0 ? feed.length : feed.length + nGen - 1;
        require(pos0 + steps <= SEQ, "seq");
        uint256 base = _arena();
        _loadKV(base, kv, pos0, steps);
        uint256 fed;
        (tokens, text, fed) = _loop(base, feed, pos0, nGen, tempQ16, seed, TOKEN_GAS);
        kvNew = _rows(base, pos0, fed);
    }

    function _loop(uint256 base, uint16[] memory feed, uint256 pos0, uint256 nGen, uint256 tempQ16, uint256 seed, uint256 reserve)
        internal
        view
        returns (uint16[] memory tokens, bytes memory text, uint256 fed)
    {
        tokens = new uint16[](nGen);
        uint256 n = 0;
        uint256 tok = feed[0];
        while (true) {
            uint256 pos = pos0 + fed;
            if (fed + 1 < feed.length) _forwardKV(base, tok, pos); else _forward(base, tok, pos);
            fed++;
            if (fed < feed.length) { tok = feed[fed]; continue; }
            if (nGen == 0) break;
            uint256 next = _next(base, tempQ16, seed, pos);
            tokens[n++] = uint16(next);
            if (next == 1 || next == 2) break;
            text = bytes.concat(text, ITokenizer(TOK).decode(tok, next));
            tok = next;
            if (n == nGen) break;
            if (reserve != 0 && gasleft() < reserve) break;
        }
        assembly ("memory-safe") { mstore(tokens, n) }
    }

    function _initKV(uint256 base, uint256 positions) internal pure returns (uint256 kvb, uint256 cap) {
        cap = (positions + 31) & ~uint256(31);
        kvb = _alloc(cap * KV_ROW);
        assembly ("memory-safe") {
            mstore(add(base, A_KVB), kvb)
            mstore(add(base, A_KVC), cap)
        }
    }

    function _loadKV(uint256 base, bytes calldata kv, uint256 pos0, uint256 steps) internal pure {
        (uint256 kvb, uint256 cap) = _initKV(base, pos0 + steps);
        assembly ("memory-safe") {
            let off := kv.offset
            for { let a := 0 } lt(a, mul(NL, KVD)) { a := add(a, 1) } {
                calldatacopy(add(kvb, mul(a, cap)), add(off, mul(a, pos0)), pos0)
            }
            off := add(off, mul(mul(NL, KVD), pos0))
            let mv := add(kvb, mul(mul(NL, KVD), cap))
            for { let l := 0 } lt(l, NL) { l := add(l, 1) } {
                calldatacopy(add(mv, mul(mul(l, cap), KVD)), add(off, mul(mul(l, pos0), KVD)), mul(pos0, KVD))
            }
            off := add(off, mul(mul(NL, KVD), pos0))
            let mm := add(mv, mul(mul(NL, KVD), cap))
            for { let a := 0 } lt(a, mul(2, mul(NL, NKV))) { a := add(a, 1) } {
                calldatacopy(add(mm, mul(a, shl(2, cap))), add(off, mul(a, shl(2, pos0))), shl(2, pos0))
            }
        }
    }

    function _forward(uint256 base, uint256 tok, uint256 pos) internal view {
        _embed(base, tok);
        for (uint256 l = 0; l < NL; l++) {
            uint256 lo = LAYER0 + l * LSTRIDE;
            _rmsnorm(base, A_XB, RMS_ATT + l * DIM * 4);
            _quantize(base, A_XB, DIM);
            _matvec(base, lo + O_WQ, 0, DIM, DIM, base + A_Q);
            _matvec(base, lo + O_WK, 0, KVD, DIM, base + A_K);
            _matvec(base, lo + O_WV, 0, KVD, DIM, base + A_V);
            _rope(base, pos);
            _storeKV(base, l, pos);
            _attention(base, l, pos);
            _quantize(base, A_XB2, DIM);
            _matvec(base, lo + O_WO, 0, DIM, DIM, base + A_XB2);
            _residual(base);
            _rmsnorm(base, A_XB, RMS_FFN + l * DIM * 4);
            _quantize(base, A_XB, DIM);
            _matvec(base, lo + O_W1, 0, HIDP, DIM, base + A_HB);
            _matvec(base, lo + O_W3, 0, HIDP, DIM, base + A_HB2);
            _swiglu(base);
            _quantize(base, A_HB, HIDP);
            _matvec(base, lo + O_W2, 0, DIM, HIDP, base + A_XB2);
            _residual(base);
        }
    }

    function _forwardKV(uint256 base, uint256 tok, uint256 pos) internal view {
        _embed(base, tok);
        for (uint256 l = 0; l < NL; l++) {
            uint256 lo = LAYER0 + l * LSTRIDE;
            _rmsnorm(base, A_XB, RMS_ATT + l * DIM * 4);
            _quantize(base, A_XB, DIM);
            if (l + 1 < NL) _matvec(base, lo + O_WQ, 0, DIM, DIM, base + A_Q);
            _matvec(base, lo + O_WK, 0, KVD, DIM, base + A_K);
            _matvec(base, lo + O_WV, 0, KVD, DIM, base + A_V);
            _rope(base, pos);
            _storeKV(base, l, pos);
            if (l + 1 == NL) break;
            _attention(base, l, pos);
            _quantize(base, A_XB2, DIM);
            _matvec(base, lo + O_WO, 0, DIM, DIM, base + A_XB2);
            _residual(base);
            _rmsnorm(base, A_XB, RMS_FFN + l * DIM * 4);
            _quantize(base, A_XB, DIM);
            _matvec(base, lo + O_W1, 0, HIDP, DIM, base + A_HB);
            _matvec(base, lo + O_W3, 0, HIDP, DIM, base + A_HB2);
            _swiglu(base);
            _quantize(base, A_HB, HIDP);
            _matvec(base, lo + O_W2, 0, DIM, HIDP, base + A_XB2);
            _residual(base);
        }
    }

    function _next(uint256 base, uint256 tempQ16, uint256 seed, uint256 pos) internal view returns (uint256 best) {
        _rmsnorm(base, A_XB, RMS_FINAL);
        _quantize(base, A_XB, DIM);
        int256 mx = type(int256).min;
        for (uint256 r0 = 0; r0 < OUTV; r0 += LBATCH) {
            _matvec(base, EMB, r0, r0 + LBATCH, DIM, base + A_LOGT);
            assembly ("memory-safe") {
                let lp := add(base, A_LOGT)
                for { let i := 0 } lt(i, LBATCH) { i := add(i, 8) } {
                        { let v := mload(add(lp, shl(5, add(i, 0)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 0)) } }
                        { let v := mload(add(lp, shl(5, add(i, 1)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 1)) } }
                        { let v := mload(add(lp, shl(5, add(i, 2)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 2)) } }
                        { let v := mload(add(lp, shl(5, add(i, 3)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 3)) } }
                        { let v := mload(add(lp, shl(5, add(i, 4)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 4)) } }
                        { let v := mload(add(lp, shl(5, add(i, 5)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 5)) } }
                        { let v := mload(add(lp, shl(5, add(i, 6)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 6)) } }
                        { let v := mload(add(lp, shl(5, add(i, 7)))) if sgt(v, mx) { mx := v best := add(r0, add(i, 7)) } }
                }
                if tempQ16 {
                    for { let i := 0 } lt(i, LBATCH) { i := add(i, 1) } {
                        let v := mload(add(lp, shl(5, i)))
                        if iszero(eq(signextend(3, v), v)) { revert(0, 0) }
                        let p := add(add(base, A_LOGITS), shl(2, add(r0, i)))
                        mstore(p, or(shl(224, and(v, 0xffffffff)), shr(32, shl(32, mload(p)))))
                    }
                }
            }
        }
        if (tempQ16 == 0) return best;
        int256 t = int256(tempQ16);
        int256 sum = 0;
        for (uint256 i = 0; i < OUTV; i++) sum += _expNeg(((_logit(base, i) - mx) * ONE) / t);
        int256 r = int256(uint256(keccak256(abi.encode(seed, pos))) % uint256(sum));
        for (uint256 i = 0; i < OUTV; i++) {
            r -= _expNeg(((_logit(base, i) - mx) * ONE) / t);
            if (r < 0) return i;
        }
    }

    function _logit(uint256 base, uint256 i) internal pure returns (int256 v) {
        assembly ("memory-safe") { v := signextend(3, shr(224, mload(add(add(base, A_LOGITS), shl(2, i))))) }
    }

    function _embed(uint256 base, uint256 tok) internal view {
        require(tok < VOCAB, "token");
        uint256 buf = base + A_WBUF;
        _copy(base, EMB + (tok / 8) * 9 * DIM, 9 * DIM, buf);
        uint256 k = tok % 8;
        assembly ("memory-safe") {
            let x := add(base, A_X)
            for { let i := 0 } lt(i, div(DIM, 32)) { i := add(i, 1) } {
                let blkp := add(buf, mul(i, 288))
                let s := shr(224, mload(add(blkp, add(256, shl(2, k)))))
                for { let b := 0 } lt(b, 8) { b := add(b, 1) } {
                    let w := mload(add(blkp, shl(5, b)))
                    for { let c := 0 } lt(c, 4) { c := add(c, 1) } {
                        let q := sub(byte(add(shl(2, k), c), w), 128)
                        mstore(add(x, shl(5, add(add(shl(5, i), shl(2, b)), c))), sar(16, mul(q, s)))
                    }
                }
            }
        }
    }

    function _rmsnorm(uint256 base, uint256 dst, uint256 gOff) internal view {
        uint256 g = base + A_WBUF;
        _copy(base, gOff, DIM * 4, g);
        uint256 x = base + A_X;
        uint256 ss;
        assembly ("memory-safe") {
            for { let i := 0 } lt(i, DIM) { i := add(i, 1) } { let v := mload(add(x, shl(5, i))) ss := add(ss, mul(v, v)) }
        }
        uint256 rms = _isqrt(ss / DIM + uint256(EPS));
        assembly ("memory-safe") {
            let d := add(base, dst)
            for { let i := 0 } lt(i, DIM) { i := add(i, 1) } {
                let gi := signextend(3, shr(224, mload(add(g, shl(2, i)))))
                mstore(add(d, shl(5, i)), sdiv(mul(mload(add(x, shl(5, i))), gi), rms))
            }
        }
    }

    function _quantize(uint256 base, uint256 src, uint256 n) internal pure {
        assembly ("memory-safe") {
            let xs := add(base, src)
            let xq := add(base, A_XQ)
            let groups := shr(5, n)
            let top := 0
            for { let g := 0 } lt(g, groups) { g := add(g, 1) } {
                let gp := add(xs, shl(10, g))
                let rec := add(xq, mul(g, 1152))
                let mx := 0
                for { let j := 0 } lt(j, 1024) { j := add(j, 256) } {
                        { let v := mload(add(gp, add(j, 0))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 32))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 64))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 96))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 128))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 160))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 192))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                        { let v := mload(add(gp, add(j, 224))) let sg := sar(255, v) v := sub(xor(v, sg), sg) if gt(v, mx) { mx := v } }
                }
                let sum := 0
                if mx {
                    let den := shl(1, mx)
                    for { let j := 0 } lt(j, 1024) { j := add(j, 256) } {
                            { let v := mload(add(gp, add(j, 0))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 0)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 32))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 32)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 64))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 64)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 96))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 96)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 128))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 128)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 160))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 160)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 192))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 192)), q) sum := add(sum, q) }
                            { let v := mload(add(gp, add(j, 224))) let sg := sar(255, v) let q := sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den) mstore(add(rec, add(j, 224)), q) sum := add(sum, q) }
                    }
                }
                if iszero(mx) { for { let j := 0 } lt(j, 1024) { j := add(j, 32) } { mstore(add(rec, j), 0) } }
                mstore(add(rec, 1024), mx)
                mstore(add(rec, 1056), add(0x200000, shl(7, sum)))
                if gt(mx, top) { top := mx }
            }
            let bits := 0
            for { } top { top := shr(1, top) } { bits := add(bits, 1) }
            if gt(bits, 32) { revert(0, 0) }
            let sh := 0
            if gt(bits, 4) { sh := sub(bits, 4) }
            let ms := mul(sub(shl(sub(64, sh), 1), 1), 0x0000000000000001000000000000000100000000000000010000000000000001)
            for { let g := 0 } lt(g, groups) { g := add(g, 1) } {
                let rec := add(xq, mul(g, 1152))
                mstore(add(rec, 1088), sh)
                mstore(add(rec, 1120), ms)
            }
            mstore(add(base, A_KC), shl(sub(32, sh), 127))
            let acc := add(xq, mul(groups, 1152))
            for { let i := 0 } lt(i, mul(KR, 64)) { i := add(i, 32) } { mstore(add(acc, i), 0) }
        }
    }

    function _matvec(uint256 base, uint256 mOff, uint256 r0, uint256 r1, uint256 C, uint256 out) internal view {
        uint256 gStride = 9 * C;
        uint256 kr = C == DIM ? KRD : KRH;
        uint256 perBatch = (WBUF / gStride) / kr * kr;
        uint256 g = r0 / 8;
        uint256 gEnd = r1 / 8;
        while (g < gEnd) {
            uint256 n = gEnd - g;
            if (n > perBatch) n = perBatch;
            _copy(base, mOff + g * gStride, n * gStride, base + A_WBUF);
            if (C == DIM) _kernelD(base, n, out + (g * 8 - r0) * 32);
            else _kernelH(base, n, out + (g * 8 - r0) * 32);
            g += n;
        }
    }

    function _kernelD(uint256 base, uint256 groups, uint256 out) internal pure {
        assembly ("memory-safe") {
            let xq := add(base, A_XQ)
            let xEnd := add(xq, 6912)
            for { let g := 0 } lt(g, groups) { g := add(g, 4) } {
                let wA := add(add(base, A_WBUF), mul(g, 1728))
                for { let xp := xq } lt(xp, xEnd) { xp := add(xp, 1152) } {
                    let l0 := 0x0020000000200000002000000020000000200000002000000020000000200000
                    let l1 := l0
                    let l2 := l0
                    let l3 := l0
                    let w0 := 0
                    let w1 := 0
                    let w2 := 0
                    let w3 := 0
                    let x := 0
                    w0 := mload(wA)
                    w1 := mload(add(wA, 1728))
                    w2 := mload(add(wA, 3456))
                    w3 := mload(add(wA, 5184))
                    x := mload(xp)
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 32))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 64))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 96))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 32))
                    w1 := mload(add(wA, 1760))
                    w2 := mload(add(wA, 3488))
                    w3 := mload(add(wA, 5216))
                    x := mload(add(xp, 128))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 160))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 192))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 224))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 64))
                    w1 := mload(add(wA, 1792))
                    w2 := mload(add(wA, 3520))
                    w3 := mload(add(wA, 5248))
                    x := mload(add(xp, 256))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 288))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 320))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 352))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 96))
                    w1 := mload(add(wA, 1824))
                    w2 := mload(add(wA, 3552))
                    w3 := mload(add(wA, 5280))
                    x := mload(add(xp, 384))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 416))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 448))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 480))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 128))
                    w1 := mload(add(wA, 1856))
                    w2 := mload(add(wA, 3584))
                    w3 := mload(add(wA, 5312))
                    x := mload(add(xp, 512))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 544))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 576))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 608))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 160))
                    w1 := mload(add(wA, 1888))
                    w2 := mload(add(wA, 3616))
                    w3 := mload(add(wA, 5344))
                    x := mload(add(xp, 640))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 672))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 704))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 736))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 192))
                    w1 := mload(add(wA, 1920))
                    w2 := mload(add(wA, 3648))
                    w3 := mload(add(wA, 5376))
                    x := mload(add(xp, 768))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 800))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 832))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 864))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 224))
                    w1 := mload(add(wA, 1952))
                    w2 := mload(add(wA, 3680))
                    w3 := mload(add(wA, 5408))
                    x := mload(add(xp, 896))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(24, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(24, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 928))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(16, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(16, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 960))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(shr(8, w2), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(shr(8, w3), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 992))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l2 := add(l2, mul(and(w2, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l3 := add(l3, mul(and(w3, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    {
                        let mx := mload(add(xp, 1024))
                        let corr := mload(add(xp, 1056))
                        let sh := mload(add(xp, 1088))
                        let ms := mload(add(xp, 1120))
                        {
                            let sw := mload(add(wA, 256))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l0, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l0), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l0), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l0), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l0), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l0), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l0), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l0), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(xEnd, add(mload(xEnd), e))
                            mstore(add(xEnd, 32), add(mload(add(xEnd, 32)), o))
                        }
                        {
                            let sw := mload(add(wA, 1984))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l1, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l1), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l1), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l1), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l1), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l1), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l1), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l1), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(add(xEnd, 64), add(mload(add(xEnd, 64)), e))
                            mstore(add(xEnd, 96), add(mload(add(xEnd, 96)), o))
                        }
                        {
                            let sw := mload(add(wA, 3712))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l2, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l2), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l2), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l2), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l2), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l2), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l2), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l2), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(add(xEnd, 128), add(mload(add(xEnd, 128)), e))
                            mstore(add(xEnd, 160), add(mload(add(xEnd, 160)), o))
                        }
                        {
                            let sw := mload(add(wA, 5440))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l3, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l3), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l3), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l3), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l3), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l3), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l3), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l3), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(add(xEnd, 192), add(mload(add(xEnd, 192)), e))
                            mstore(add(xEnd, 224), add(mload(add(xEnd, 224)), o))
                        }
                    }
                    wA := add(wA, 288)
                }
                let D := mload(add(base, A_KC))
                let o := add(out, shl(8, g))
                let a := 0
                let t := 0
                a := mload(add(xEnd, 0)) mstore(add(xEnd, 0), 0)
                t := signextend(7, a) mstore(add(o, 224), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 160), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 96), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 32), sdiv(a, D))
                a := mload(add(xEnd, 32)) mstore(add(xEnd, 32), 0)
                t := signextend(7, a) mstore(add(o, 192), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 128), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 64), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 0), sdiv(a, D))
                a := mload(add(xEnd, 64)) mstore(add(xEnd, 64), 0)
                t := signextend(7, a) mstore(add(o, 480), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 416), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 352), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 288), sdiv(a, D))
                a := mload(add(xEnd, 96)) mstore(add(xEnd, 96), 0)
                t := signextend(7, a) mstore(add(o, 448), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 384), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 320), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 256), sdiv(a, D))
                a := mload(add(xEnd, 128)) mstore(add(xEnd, 128), 0)
                t := signextend(7, a) mstore(add(o, 736), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 672), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 608), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 544), sdiv(a, D))
                a := mload(add(xEnd, 160)) mstore(add(xEnd, 160), 0)
                t := signextend(7, a) mstore(add(o, 704), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 640), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 576), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 512), sdiv(a, D))
                a := mload(add(xEnd, 192)) mstore(add(xEnd, 192), 0)
                t := signextend(7, a) mstore(add(o, 992), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 928), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 864), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 800), sdiv(a, D))
                a := mload(add(xEnd, 224)) mstore(add(xEnd, 224), 0)
                t := signextend(7, a) mstore(add(o, 960), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 896), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 832), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 768), sdiv(a, D))
            }
        }
    }

    function _kernelH(uint256 base, uint256 groups, uint256 out) internal pure {
        assembly ("memory-safe") {
            let xq := add(base, A_XQ)
            let xEnd := add(xq, 18432)
            for { let g := 0 } lt(g, groups) { g := add(g, 2) } {
                let wA := add(add(base, A_WBUF), mul(g, 4608))
                for { let xp := xq } lt(xp, xEnd) { xp := add(xp, 1152) } {
                    let l0 := 0x0020000000200000002000000020000000200000002000000020000000200000
                    let l1 := l0
                    let w0 := 0
                    let w1 := 0
                    let x := 0
                    w0 := mload(wA)
                    w1 := mload(add(wA, 4608))
                    x := mload(xp)
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 32))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 64))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 96))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 32))
                    w1 := mload(add(wA, 4640))
                    x := mload(add(xp, 128))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 160))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 192))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 224))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 64))
                    w1 := mload(add(wA, 4672))
                    x := mload(add(xp, 256))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 288))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 320))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 352))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 96))
                    w1 := mload(add(wA, 4704))
                    x := mload(add(xp, 384))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 416))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 448))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 480))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 128))
                    w1 := mload(add(wA, 4736))
                    x := mload(add(xp, 512))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 544))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 576))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 608))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 160))
                    w1 := mload(add(wA, 4768))
                    x := mload(add(xp, 640))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 672))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 704))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 736))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 192))
                    w1 := mload(add(wA, 4800))
                    x := mload(add(xp, 768))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 800))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 832))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 864))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    w0 := mload(add(wA, 224))
                    w1 := mload(add(wA, 4832))
                    x := mload(add(xp, 896))
                    l0 := add(l0, mul(and(shr(24, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(24, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 928))
                    l0 := add(l0, mul(and(shr(16, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(16, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 960))
                    l0 := add(l0, mul(and(shr(8, w0), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(shr(8, w1), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    x := mload(add(xp, 992))
                    l0 := add(l0, mul(and(w0, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    l1 := add(l1, mul(and(w1, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    {
                        let mx := mload(add(xp, 1024))
                        let corr := mload(add(xp, 1056))
                        let sh := mload(add(xp, 1088))
                        let ms := mload(add(xp, 1120))
                        {
                            let sw := mload(add(wA, 256))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l0, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l0), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l0), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l0), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l0), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l0), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l0), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l0), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(xEnd, add(mload(xEnd), e))
                            mstore(add(xEnd, 32), add(mload(add(xEnd, 32)), o))
                        }
                        {
                            let sw := mload(add(wA, 4864))
                            let E := and(shr(sh, mul(and(sw, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let O := and(shr(sh, mul(and(shr(32, sw), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff), mx)), ms)
                            let e := mul(sub(and(l1, 0xffffffff), corr), and(E, 0xffffffffffffffff))
                            let o := mul(sub(and(shr(32, l1), 0xffffffff), corr), and(O, 0xffffffffffffffff))
                            e := add(e, mul(sub(and(shr(64, l1), 0xffffffff), corr), and(E, shl(64, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(96, l1), 0xffffffff), corr), and(O, shl(64, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(128, l1), 0xffffffff), corr), and(E, shl(128, 0xffffffffffffffff))))
                            o := add(o, mul(sub(and(shr(160, l1), 0xffffffff), corr), and(O, shl(128, 0xffffffffffffffff))))
                            e := add(e, mul(sub(and(shr(192, l1), 0xffffffff), corr), and(E, shl(192, 0xffffffffffffffff))))
                            o := add(o, mul(sub(shr(224, l1), corr), and(O, shl(192, 0xffffffffffffffff))))
                            mstore(add(xEnd, 64), add(mload(add(xEnd, 64)), e))
                            mstore(add(xEnd, 96), add(mload(add(xEnd, 96)), o))
                        }
                    }
                    wA := add(wA, 288)
                }
                let D := mload(add(base, A_KC))
                let o := add(out, shl(8, g))
                let a := 0
                let t := 0
                a := mload(add(xEnd, 0)) mstore(add(xEnd, 0), 0)
                t := signextend(7, a) mstore(add(o, 224), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 160), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 96), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 32), sdiv(a, D))
                a := mload(add(xEnd, 32)) mstore(add(xEnd, 32), 0)
                t := signextend(7, a) mstore(add(o, 192), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 128), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 64), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 0), sdiv(a, D))
                a := mload(add(xEnd, 64)) mstore(add(xEnd, 64), 0)
                t := signextend(7, a) mstore(add(o, 480), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 416), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 352), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 288), sdiv(a, D))
                a := mload(add(xEnd, 96)) mstore(add(xEnd, 96), 0)
                t := signextend(7, a) mstore(add(o, 448), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 384), sdiv(t, D)) a := sar(64, sub(a, t))
                t := signextend(7, a) mstore(add(o, 320), sdiv(t, D)) a := sar(64, sub(a, t))
                mstore(add(o, 256), sdiv(a, D))
            }
        }
    }

    function _rope(uint256 base, uint256 pos) internal view {
        uint256 half = HS / 2;
        uint256 cs = base + A_WBUF;
        _copy(base, COS + pos * half * 4, half * 4, cs);
        _copy(base, SIN + pos * half * 4, half * 4, cs + half * 4);
        assembly ("memory-safe") {
            function rot(p, c, s) {
                let a := mload(p)
                let b := mload(add(p, 32))
                mstore(p, sar(16, sub(mul(a, c), mul(b, s))))
                mstore(add(p, 32), sar(16, add(mul(a, s), mul(b, c))))
            }
            let q := add(base, A_Q)
            let k := add(base, A_K)
            for { let i := 0 } lt(i, DIM) { i := add(i, 2) } {
                let fi := shl(1, mod(i, HS))
                let c := signextend(3, shr(224, mload(add(cs, fi))))
                let s := signextend(3, shr(224, mload(add(add(cs, mul(half, 4)), fi))))
                rot(add(q, shl(5, i)), c, s)
                if lt(i, KVD) { rot(add(k, shl(5, i)), c, s) }
            }
        }
    }

    function _storeKV(uint256 base, uint256 l, uint256 pos) internal pure {
        assembly ("memory-safe") {
            let kvb := mload(add(base, A_KVB))
            let cap := mload(add(base, A_KVC))
            let mm := add(kvb, mul(mul(2, mul(NL, KVD)), cap))
            for { let part := 0 } lt(part, 2) { part := add(part, 1) } {
                let src := add(base, add(A_K, mul(part, mul(KVD, 32))))
                for { let h := 0 } lt(h, NKV) { h := add(h, 1) } {
                    let hp := add(src, mul(h, mul(HS, 32)))
                    let mx := 0
                    for { let i := 0 } lt(i, HS) { i := add(i, 1) } {
                        let v := mload(add(hp, shl(5, i)))
                        if slt(v, 0) { v := sub(0, v) }
                        if gt(v, mx) { mx := v }
                    }
                    if gt(mx, 0xffffffff) { revert(0, 0) }
                    let dst := add(add(kvb, mul(mul(add(mul(l, NKV), h), HS), cap)), pos)
                    let step := cap
                    if part {
                        dst := add(add(kvb, mul(mul(NL, KVD), cap)), add(mul(add(mul(l, cap), pos), KVD), mul(h, HS)))
                        step := 1
                    }
                    let den := shl(1, mx)
                    if iszero(mx) { den := 1 }
                    for { let i := 0 } lt(i, HS) { i := add(i, 1) } {
                        let v := mload(add(hp, shl(5, i)))
                        let sg := sar(255, v)
                        mstore8(add(dst, mul(i, step)), add(sdiv(add(mul(v, 254), sub(xor(mx, sg), sg)), den), 128))
                    }
                    let m := add(add(mm, mul(add(mul(part, mul(NL, NKV)), add(mul(l, NKV), h)), shl(2, cap))), shl(2, pos))
                    mstore8(m, shr(24, mx))
                    mstore8(add(m, 1), shr(16, mx))
                    mstore8(add(m, 2), shr(8, mx))
                    mstore8(add(m, 3), mx)
                }
            }
        }
    }

    function _attention(uint256 base, uint256 l, uint256 pos) internal pure {
        assembly ("memory-safe") {
            function expneg(x) -> r {
                if sgt(x, sub(0, 1048576)) {
                    let y := sar(16, mul(sub(0, x), 94548))
                    let f := and(y, 0xffff)
                    let p := sub(sar(16, mul(630, f)), 3638)
                    p := add(sar(16, mul(p, f)), 15743)
                    p := sub(sar(16, mul(p, f)), 45426)
                    p := add(sar(16, mul(p, f)), 65536)
                    r := sar(sar(16, y), p)
                }
            }
            function score(dot, qmax, kmax) -> r {
                r := sar(16, mul(sar(16, sdiv(mul(mul(dot, qmax), kmax), 8322945)), INV_SQRT_HS))
            }
            let n := add(pos, 1)
            let att := add(base, A_ATT)
            let qi := add(base, A_QI)
            for { let h := 0 } lt(h, NH) { h := add(h, 1) } {
                let kvh := div(h, div(NH, NKV))
                {
                    let qmax := 0
                    let qp := add(add(base, A_Q), mul(h, mul(HS, 32)))
                    for { let i := 0 } lt(i, HS) { i := add(i, 1) } {
                        let v := mload(add(qp, shl(5, i)))
                        if slt(v, 0) { v := sub(0, v) }
                        if gt(v, qmax) { qmax := v }
                    }
                    let qsum := 0
                    for { let i := 0 } lt(i, HS) { i := add(i, 1) } {
                        let q := 0
                        if qmax {
                            let v := mload(add(qp, shl(5, i)))
                            switch slt(v, 0)
                            case 0 { q := sdiv(add(mul(v, 131070), qmax), shl(1, qmax)) }
                            default { q := sdiv(sub(mul(v, 131070), qmax), shl(1, qmax)) }
                        }
                        mstore(add(qi, shl(5, i)), q)
                        qsum := add(qsum, q)
                    }
                    mstore(add(qi, mul(HS, 32)), qmax)
                    mstore(add(qi, mul(add(HS, 1), 32)), add(shl(30, 1), shl(7, qsum)))
                }
                let mx := sub(0, shl(255, 1))
                {
                    let cap := mload(add(base, A_KVC))
                    mstore(add(qi, 1088), add(mload(add(base, A_KVB)), mul(mul(add(mul(l, NKV), kvh), HS), cap)))
                    mstore(add(qi, 1120), add(add(mload(add(base, A_KVB)), mul(mul(2, mul(NL, KVD)), cap)), mul(add(mul(l, NKV), kvh), shl(2, cap))))
                    for { let b := 0 } lt(b, n) { b := add(b, 32) } {
                        let l0 := 0x4000000040000000400000004000000040000000400000004000000040000000
                        let l1 := l0
                        let l2 := l0
                        let l3 := l0
                        let kp := add(mload(add(qi, 1088)), b)
                        let w := 0
                        let x := 0
                    for { let i8 := 0 } lt(i8, HS) { i8 := add(i8, 8) } {
                        let q8 := add(qi, shl(5, i8))
                        w := mload(kp) x := mload(q8) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 32)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 64)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 96)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 128)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 160)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 192)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        w := mload(kp) x := mload(add(q8, 224)) kp := add(kp, cap)
                        l0 := add(l0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l1 := add(l1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                        l2 := add(l2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x)) l3 := add(l3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), x))
                    }
                        let t := 0
                        let d := 0
                    let kEnd := shr(2, add(sub(n, b), 3))
                    if gt(kEnd, 8) { kEnd := 8 }
                    for { let k := 0 } lt(k, kEnd) { k := add(k, 1) } {
                        t := add(b, add(shl(2, k), 0)) if lt(t, n) { d := score(sub(and(shr(sub(224, shl(5, k)), l0), 0xffffffff), mload(add(qi, 1056))), mload(add(qi, 1024)), shr(224, mload(add(mload(add(qi, 1120)), shl(2, t))))) mstore(add(att, shl(5, t)), d) if sgt(d, mx) { mx := d } }
                        t := add(b, add(shl(2, k), 1)) if lt(t, n) { d := score(sub(and(shr(sub(224, shl(5, k)), l1), 0xffffffff), mload(add(qi, 1056))), mload(add(qi, 1024)), shr(224, mload(add(mload(add(qi, 1120)), shl(2, t))))) mstore(add(att, shl(5, t)), d) if sgt(d, mx) { mx := d } }
                        t := add(b, add(shl(2, k), 2)) if lt(t, n) { d := score(sub(and(shr(sub(224, shl(5, k)), l2), 0xffffffff), mload(add(qi, 1056))), mload(add(qi, 1024)), shr(224, mload(add(mload(add(qi, 1120)), shl(2, t))))) mstore(add(att, shl(5, t)), d) if sgt(d, mx) { mx := d } }
                        t := add(b, add(shl(2, k), 3)) if lt(t, n) { d := score(sub(and(shr(sub(224, shl(5, k)), l3), 0xffffffff), mload(add(qi, 1056))), mload(add(qi, 1024)), shr(224, mload(add(mload(add(qi, 1120)), shl(2, t))))) mstore(add(att, shl(5, t)), d) if sgt(d, mx) { mx := d } }
                    }
                    }
                }
                let sum := 0
                let sh := 0
                {
                    let kvb := mload(add(base, A_KVB))
                    let cap := mload(add(base, A_KVC))
                    let vmp := add(add(kvb, mul(add(mul(2, mul(NL, KVD)), mul(4, mul(NL, NKV))), cap)), mul(add(mul(l, NKV), kvh), shl(2, cap)))
                    let u := 0
                    for { let t := 0 } lt(t, n) { t := add(t, 1) } {
                        let ap := add(att, shl(5, t))
                        let e := expneg(sub(mload(ap), mx))
                        sum := add(sum, e)
                        let ut := mul(e, shr(224, mload(add(vmp, shl(2, t)))))
                        mstore(ap, ut)
                        u := add(u, ut)
                    }
                    let bits := 0
                    for { } u { u := shr(1, u) } { bits := add(bits, 1) }
                    if gt(bits, 23) { sh := sub(bits, 23) }
                }
                let attEnd := add(att, shl(5, n))
                let ca := 0
                for { let ap := att } lt(ap, attEnd) { ap := add(ap, 32) } { ca := add(ca, shr(sh, mload(ap))) }
                ca := shl(7, ca)
                let den := mul(127, sum)
                let vrow := 0
                {
                    let kvb := mload(add(base, A_KVB))
                    let cap := mload(add(base, A_KVC))
                    vrow := add(add(kvb, mul(mul(NL, KVD), cap)), add(mul(mul(l, cap), KVD), mul(kvh, HS)))
                }
                let op := add(add(base, A_XB2), mul(h, mul(HS, 32)))
                {
                    let a0 := 0 let a1 := 0 let a2 := 0 let a3 := 0
                    let vp := vrow
                    for { let ap := att } lt(ap, attEnd) { ap := add(ap, 32) } {
                        let a := shr(sh, mload(ap))
                        let w := mload(vp)
                        a0 := add(a0, mul(and(shr(24, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), a)) a1 := add(a1, mul(and(shr(16, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), a))
                        a2 := add(a2, mul(and(shr(8, w), 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), a)) a3 := add(a3, mul(and(w, 0x000000ff000000ff000000ff000000ff000000ff000000ff000000ff000000ff), a))
                        vp := add(vp, KVD)
                    }
                    mstore(add(op, 0), sdiv(shl(sh, sub(shr(224, a0), ca)), den))
                    mstore(add(op, 32), sdiv(shl(sh, sub(shr(224, a1), ca)), den))
                    mstore(add(op, 64), sdiv(shl(sh, sub(shr(224, a2), ca)), den))
                    mstore(add(op, 96), sdiv(shl(sh, sub(shr(224, a3), ca)), den))
                    mstore(add(op, 128), sdiv(shl(sh, sub(and(shr(192, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 160), sdiv(shl(sh, sub(and(shr(192, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 192), sdiv(shl(sh, sub(and(shr(192, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 224), sdiv(shl(sh, sub(and(shr(192, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 256), sdiv(shl(sh, sub(and(shr(160, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 288), sdiv(shl(sh, sub(and(shr(160, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 320), sdiv(shl(sh, sub(and(shr(160, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 352), sdiv(shl(sh, sub(and(shr(160, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 384), sdiv(shl(sh, sub(and(shr(128, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 416), sdiv(shl(sh, sub(and(shr(128, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 448), sdiv(shl(sh, sub(and(shr(128, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 480), sdiv(shl(sh, sub(and(shr(128, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 512), sdiv(shl(sh, sub(and(shr(96, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 544), sdiv(shl(sh, sub(and(shr(96, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 576), sdiv(shl(sh, sub(and(shr(96, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 608), sdiv(shl(sh, sub(and(shr(96, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 640), sdiv(shl(sh, sub(and(shr(64, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 672), sdiv(shl(sh, sub(and(shr(64, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 704), sdiv(shl(sh, sub(and(shr(64, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 736), sdiv(shl(sh, sub(and(shr(64, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 768), sdiv(shl(sh, sub(and(shr(32, a0), 0xffffffff), ca)), den))
                    mstore(add(op, 800), sdiv(shl(sh, sub(and(shr(32, a1), 0xffffffff), ca)), den))
                    mstore(add(op, 832), sdiv(shl(sh, sub(and(shr(32, a2), 0xffffffff), ca)), den))
                    mstore(add(op, 864), sdiv(shl(sh, sub(and(shr(32, a3), 0xffffffff), ca)), den))
                    mstore(add(op, 896), sdiv(shl(sh, sub(and(a0, 0xffffffff), ca)), den))
                    mstore(add(op, 928), sdiv(shl(sh, sub(and(a1, 0xffffffff), ca)), den))
                    mstore(add(op, 960), sdiv(shl(sh, sub(and(a2, 0xffffffff), ca)), den))
                    mstore(add(op, 992), sdiv(shl(sh, sub(and(a3, 0xffffffff), ca)), den))
                }
            }
        }
    }

    function _rows(uint256 base, uint256 p0, uint256 cnt) internal pure returns (bytes memory r) {
        r = new bytes(cnt * KV_ROW);
        assembly ("memory-safe") {
            let kvb := mload(add(base, A_KVB))
            let cap := mload(add(base, A_KVC))
            let o := add(r, 32)
            let mv := add(kvb, mul(mul(NL, KVD), cap))
            let mm := add(mv, mul(mul(NL, KVD), cap))
            for { let p := p0 } lt(p, add(p0, cnt)) { p := add(p, 1) } {
                for { let l := 0 } lt(l, NL) { l := add(l, 1) } {
                    for { let i := 0 } lt(i, KVD) { i := add(i, 1) } {
                        mstore8(add(o, i), byte(0, mload(add(add(kvb, mul(add(mul(l, KVD), i), cap)), p))))
                    }
                    mcopy(add(o, KVD), add(mv, mul(add(mul(l, cap), p), KVD)), KVD)
                    o := add(o, mul(2, KVD))
                    for { let part := 0 } lt(part, 2) { part := add(part, 1) } {
                        for { let h := 0 } lt(h, NKV) { h := add(h, 1) } {
                            let a := add(mul(part, mul(NL, NKV)), add(mul(l, NKV), h))
                            mstore(o, or(and(mload(o), not(shl(224, 0xffffffff))), shl(224, shr(224, mload(add(add(mm, mul(a, shl(2, cap))), shl(2, p)))))))
                            o := add(o, 4)
                        }
                    }
                }
            }
        }
    }

    function _residual(uint256 base) internal pure {
        assembly ("memory-safe") {
            let x := add(base, A_X)
            let y := add(base, A_XB2)
            for { let i := 0 } lt(i, DIM) { i := add(i, 1) } {
                let p := add(x, shl(5, i))
                mstore(p, add(mload(p), mload(add(y, shl(5, i)))))
            }
        }
    }

    function _swiglu(uint256 base) internal pure {
        assembly ("memory-safe") {
            function expneg(x) -> r {
                if sgt(x, sub(0, 1048576)) {
                    let y := sar(16, mul(sub(0, x), 94548))
                    let f := and(y, 0xffff)
                    let p := sub(sar(16, mul(630, f)), 3638)
                    p := add(sar(16, mul(p, f)), 15743)
                    p := sub(sar(16, mul(p, f)), 45426)
                    p := add(sar(16, mul(p, f)), 65536)
                    r := sar(sar(16, y), p)
                }
            }
            let h1 := add(base, A_HB)
            let h3 := add(base, A_HB2)
            for { let i := 0 } lt(i, HID) { i := add(i, 1) } {
                let p := add(h1, shl(5, i))
                let x := mload(p)
                let sg := 0
                switch slt(x, 0)
                case 0 { sg := sdiv(0x100000000, add(65536, expneg(sub(0, x)))) }
                default { let e := expneg(x) sg := sdiv(shl(16, e), add(65536, e)) }
                mstore(p, sar(16, mul(sar(16, mul(x, sg)), mload(add(h3, shl(5, i))))))
            }
        }
    }

    function _arena() internal view returns (uint256 base) {
        base = _alloc(ARENA);
        address w = W;
        assembly ("memory-safe") { extcodecopy(w, add(base, A_ADDRS), 1, mul(NCHUNKS, 20)) }
    }

    function _alloc(uint256 len) internal pure returns (uint256 p) {
        assembly ("memory-safe") {
            p := mload(0x40)
            mstore(0x40, and(add(add(p, len), 63), not(31)))
        }
    }

    function _copy(uint256 base, uint256 off, uint256 len, uint256 dst) internal view {
        assembly ("memory-safe") {
            let addrs := add(base, A_ADDRS)
            for { } gt(len, 0) { } {
                let idx := div(off, CH)
                let within := mod(off, CH)
                let n := sub(CH, within)
                if gt(n, len) { n := len }
                let a := shr(96, mload(add(addrs, mul(idx, 20))))
                extcodecopy(a, dst, add(1, within), n)
                off := add(off, n)
                dst := add(dst, n)
                len := sub(len, n)
            }
        }
    }

    function _ld(uint256 p) internal pure returns (uint256 v) {
        assembly ("memory-safe") { v := mload(p) }
    }

    function _st(uint256 p, uint256 v) internal pure {
        assembly ("memory-safe") { mstore(p, v) }
    }

    function _i32(uint256 p) internal pure returns (int256 r) {
        assembly ("memory-safe") { r := signextend(3, shr(224, mload(p))) }
    }

    function _expNeg(int256 x) internal pure returns (int256) {
        if (x <= -16 * ONE) return 0;
        int256 y = (-x * 94548) >> 16;
        int256 n = y >> 16;
        int256 f = y & 0xFFFF;
        int256 p = 630;
        p = ((p * f) >> 16) - 3638;
        p = ((p * f) >> 16) + 15743;
        p = ((p * f) >> 16) - 45426;
        p = ((p * f) >> 16) + ONE;
        return p >> uint256(n);
    }

    function _silu(int256 x) internal pure returns (int256) {
        int256 s;
        if (x >= 0) { int256 e = _expNeg(-x); s = (ONE * ONE) / (ONE + e); }
        else { int256 e = _expNeg(x); s = (e * ONE) / (ONE + e); }
        return (x * s) >> 16;
    }

    function _isqrt(uint256 a) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            if a {
                let bits := 0
                for { let t := a } t { t := shr(1, t) } { bits := add(bits, 1) }
                r := shl(shr(1, add(bits, 1)), 1)
                let y := shr(1, add(div(a, r), r))
                for { } lt(y, r) { } { r := y y := shr(1, add(div(a, y), y)) }
            }
        }
    }
}
