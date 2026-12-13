// SPDX-License-Identifier: MIT
// Website: https://opmind.chat
// Twitter: https://x.com/opmindchat
pragma solidity ^0.8.24;

abstract contract ConfigOpMind {
    uint256 internal constant DIM = 192;
    uint256 internal constant HIDP = 512;
    uint256 internal constant HID = 512;
    uint256 internal constant NL = 3;
    uint256 internal constant NH = 6;
    uint256 internal constant NKV = 6;
    uint256 internal constant HS = 32;
    uint256 internal constant KVD = 192;
    uint256 internal constant VOCAB = 8192;
    uint256 internal constant SEQ = 256;
    uint256 internal constant OUTV = 2048;
    uint256 internal constant RMS_ATT = 0;
    uint256 internal constant RMS_FFN = 2304;
    uint256 internal constant RMS_FINAL = 4608;
    uint256 internal constant COS = 5376;
    uint256 internal constant SIN = 21760;
    uint256 internal constant EMB = 38144;
    uint256 internal constant LAYER0 = 1807616;
    uint256 internal constant O_WQ = 0;
    uint256 internal constant O_WK = 41472;
    uint256 internal constant O_WV = 82944;
    uint256 internal constant O_WO = 124416;
    uint256 internal constant O_W1 = 165888;
    uint256 internal constant O_W2 = 276480;
    uint256 internal constant O_W3 = 387072;
    uint256 internal constant LSTRIDE = 497664;
    uint256 internal constant BLOB_SIZE = 3300608;
    uint256 internal constant NCHUNKS = 135;
    int256 internal constant INV_SQRT_HS = 11585;
}
