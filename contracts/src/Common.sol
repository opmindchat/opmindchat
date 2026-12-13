// SPDX-License-Identifier: MIT
// Website: https://opmind.chat
// Twitter: https://x.com/opmindchat
pragma solidity ^0.8.24;

abstract contract Common {
    uint256 internal constant CH = 24575;

    function _alloc(uint256 len) internal pure returns (uint256 p) {
        assembly ("memory-safe") {
            p := mload(0x40)
            mstore(0x40, and(add(add(p, len), 63), not(31)))
        }
    }

    function _fetch(address index, uint256 off, uint256 len, uint256 dst) internal view {
        while (len > 0) {
            uint256 idx = off / CH;
            uint256 within = off % CH;
            uint256 n = CH - within;
            if (n > len) n = len;
            assembly ("memory-safe") {
                extcodecopy(index, 0, add(1, mul(idx, 20)), 20)
                let a := shr(96, mload(0))
                extcodecopy(a, dst, add(1, within), n)
            }
            off += n; dst += n; len -= n;
        }
    }

    function _load(address index, uint256 off, uint256 len) internal view returns (uint256 p) {
        p = _alloc(len);
        _fetch(index, off, len, p);
    }

    function _ri8(uint256 p) internal pure returns (int256 r) {
        assembly ("memory-safe") { r := signextend(0, byte(0, mload(p))) }
    }
    function _ri32(uint256 p) internal pure returns (int256 r) {
        assembly ("memory-safe") { r := signextend(3, shr(224, mload(p))) }
    }
    function _u32(uint256 p) internal pure returns (uint256 r) {
        assembly ("memory-safe") { r := shr(224, mload(p)) }
    }
    function _u16(uint256 p) internal pure returns (uint256 r) {
        assembly ("memory-safe") { r := shr(240, mload(p)) }
    }
    function _cd32(uint256 p) internal pure returns (int256 r) {
        assembly ("memory-safe") { r := signextend(3, shr(224, calldataload(p))) }
    }
}
