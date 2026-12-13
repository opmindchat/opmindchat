// SPDX-License-Identifier: MIT
// Website: https://opmind.chat
// Twitter: https://x.com/opmindchat
pragma solidity ^0.8.28;

import {ERC721} from "@openzeppelin/contracts/token/ERC721/ERC721.sol";
import {Base64} from "@openzeppelin/contracts/utils/Base64.sol";
import {Strings} from "@openzeppelin/contracts/utils/Strings.sol";

interface IOpMind {
    function ask(string calldata prompt, uint256 maxTokens) external view returns (string memory);
}

contract OpMindAnswers is ERC721 {
    using Strings for uint256;

    uint256 public constant MAX_SUPPLY = 1000;
    uint256 public constant MAX_PER_WALLET = 5;
    uint256 public constant MAX_TOKENS = 64;
    uint256 public constant MAX_PROMPT = 99;
    uint256 public constant THINK_GAS = 500_000_000;
    uint256 private constant DRAW_GAS = 12_000_000;

    string private constant NO_GAS = "Not enough gas here to think. Read me on BscScan to see my answer.";
    bytes private constant W = hex"00aa01130176027501a8024f020d00eb015a015a01c1021300db01aa00db010201cd00f801940175018a0183019b016d01b5019e012b012d0213021302130166029901c901df01db021801c6019b0202022100fa00fb01f3019e0299021e021c01d5021d020d01a801cd021901ca028d022101de01ab01460100014601af0174016301da01af015f01da015c0111019101dc0120010a01bf00f002e90209019e01c201a90170012e011001fc019c026101c201a20181014000fc01400213";

    IOpMind public immutable opmind;
    address public immutable fonts;
    uint256 public immutable serifLength;
    uint256 public immutable monoLength;
    uint256 public totalSupply;
    mapping(address => uint256) public mintedBy;

    struct Entry {
        string prompt;
        uint64 blockNumber;
    }

    mapping(uint256 => Entry) private _entries;
    mapping(bytes32 => uint256) private _byPrompt;
    bool private transient _minting;

    event Asked(uint256 indexed tokenId, address indexed to, string prompt);

    error OnePerTransaction();
    error SoldOut();
    error WalletLimit();
    error BadText();
    error PromptTaken(uint256 tokenId);

    constructor(address opmind_, address fonts_, uint256 serifLength_, uint256 monoLength_)
        ERC721("OpMind Answers", "ANSWER")
    {
        opmind = IOpMind(opmind_);
        fonts = fonts_;
        serifLength = serifLength_;
        monoLength = monoLength_;
    }

    function mint(string calldata prompt) external returns (uint256 id) {
        if (_minting) revert OnePerTransaction();
        _minting = true;
        if (totalSupply >= MAX_SUPPLY) revert SoldOut();
        if (mintedBy[msg.sender] >= MAX_PER_WALLET) revert WalletLimit();
        _check(bytes(prompt), MAX_PROMPT);
        bytes32 key = _key(bytes(prompt));
        if (_byPrompt[key] != 0) revert PromptTaken(_byPrompt[key]);
        id = ++totalSupply;
        mintedBy[msg.sender] += 1;
        _byPrompt[key] = id;
        _entries[id] = Entry(prompt, uint64(block.number));
        _mint(msg.sender, id);
        emit Asked(id, msg.sender, prompt);
    }

    function tokenOfPrompt(string calldata prompt) external view returns (uint256) {
        return _byPrompt[_key(bytes(prompt))];
    }

    function question(uint256 id) external view returns (string memory prompt, uint256 blockNumber) {
        _requireOwned(id);
        Entry storage e = _entries[id];
        return (e.prompt, e.blockNumber);
    }

    function answer(uint256 id) external view returns (string memory) {
        _requireOwned(id);
        (bytes memory a,) = _ask(_entries[id].prompt);
        return string(a);
    }

    function image(uint256 id) external view returns (string memory) {
        _requireOwned(id);
        Entry storage e = _entries[id];
        (bytes memory a, bool ok) = _ask(e.prompt);
        return string(_render(bytes(e.prompt), a, id, e.blockNumber, ok));
    }

    function tokenURI(uint256 id) public view override returns (string memory) {
        _requireOwned(id);
        Entry storage e = _entries[id];
        bytes memory p = bytes(e.prompt);
        (bytes memory a, bool ok) = _ask(e.prompt);
        string memory n = id.toString();
        bytes memory json = abi.encodePacked(
            '{"name":"OpMind Answer #',
            n,
            '","description":"Question: ',
            _json(p),
            ok ? bytes.concat("\\n\\nAnswer: ", _json(a)) : bytes(""),
            "\\n\\nThe answer is not stored: OpMind, a language model inside smart contracts on BNB Smart Chain, writes it "
            "again every time this token is read. It needs a read call with 500M gas, like BscScan's Read Contract.",
            '","image":"data:image/svg+xml;base64,',
            Base64.encode(_render(p, a, id, e.blockNumber, ok)),
            '","attributes":[',
            ok ? bytes.concat('{"trait_type":"Words","value":', bytes(_words(a).toString()), "},") : bytes(""),
            '{"display_type":"number","trait_type":"Block","value":',
            uint256(e.blockNumber).toString(),
            "}]}"
        );
        return string.concat("data:application/json;base64,", Base64.encode(json));
    }

    function render(string memory prompt, string memory answer_, uint256 id, uint256 blockNumber)
        public
        view
        returns (string memory)
    {
        return string(_render(bytes(prompt), _clean(bytes(answer_)), id, blockNumber, true));
    }

    function _ask(string memory prompt) private view returns (bytes memory, bool) {
        if (gasleft() < THINK_GAS) return (bytes(NO_GAS), false);
        try opmind.ask{gas: gasleft() - DRAW_GAS}(prompt, MAX_TOKENS) returns (string memory r) {
            return (_clean(bytes(r)), true);
        } catch {
            return (bytes(NO_GAS), false);
        }
    }

    function _render(bytes memory p, bytes memory a, uint256 id, uint256 blockNumber, bool ok)
        private
        view
        returns (bytes memory o)
    {
        bytes memory w = W;
        o = abi.encodePacked(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" width="1000" height="1000"><style>'
            "@font-face{font-family:S;font-style:italic;src:url(data:font/woff2;base64,",
            Base64.encode(_data(0, serifLength)),
            ")}@font-face{font-family:M;src:url(data:font/woff2;base64,",
            Base64.encode(_data(serifLength, monoLength)),
            ")}text{font-kerning:none;font-variant-ligatures:none}"
            ".s{font-family:S,Georgia,serif;font-style:italic;fill:",
            ok ? bytes("#16140F") : bytes("#9E9787"),
            "}"
            ".m{font-family:M,ui-monospace,monospace;font-size:21px;fill:#625C50}"
            ".l{font-family:M,ui-monospace,monospace;font-size:15px;letter-spacing:2.1px;fill:#625C50}"
            '</style><rect width="1000" height="1000" fill="#F1ECE1"/>',
            _data(serifLength + monoLength, fonts.code.length - 1 - serifLength - monoLength),
            '<text class="l" x="945" y="100" text-anchor="end">NO. ',
            _pad4(id),
            ' / 1000</text><path d="M55 144.5H945M55 766.5H945" stroke="#D6CEBC"/>'
        );
        o = bytes.concat(o, _question(p, w), _answer(a, w), _footer(p, blockNumber));
    }

    function _question(bytes memory p, bytes memory w) private pure returns (bytes memory o) {
        bytes memory call = abi.encodePacked('ask("', p, '", 64)');
        (uint256[] memory st, uint256[] memory en,, uint256 n) = _wrap(call, 42380, true, w);
        uint256 y = 233;
        for (uint256 i = 0; i < n; i++) {
            o = bytes.concat(
                o,
                '<text class="m" x="55" y="',
                bytes(y.toString()),
                '" xml:space="preserve">',
                _xml(call, st[i], en[i]),
                "</text>"
            );
            y += 34;
        }
    }

    function _answer(bytes memory a, bytes memory w) private pure returns (bytes memory o) {
        uint256[6] memory sizes = [uint256(144), 89, 72, 55, 44, 34];
        uint256 size;
        uint256 lh;
        uint256[] memory st;
        uint256[] memory en;
        uint256[] memory wd;
        uint256 n;
        for (uint256 k = 0; k < 6; k++) {
            size = sizes[k];
            (st, en, wd, n) = _wrap(a, 890000 / size, false, w);
            lh = size * 118 / 100;
            if (n * lh <= 356 || k == 5) break;
        }
        uint256 y = 377 + size * 80 / 100;
        bytes memory fs = bytes(size.toString());
        for (uint256 i = 0; i < n; i++) {
            o = bytes.concat(
                o,
                '<text class="s" x="55" y="',
                bytes(y.toString()),
                '" font-size="',
                fs,
                '">',
                _xml(a, st[i], en[i]),
                "</text>"
            );
            y += lh;
        }
        y -= lh;
        uint256 sq = size * 236 / 1000;
        uint256 x = 55 + (n > 0 ? wd[n - 1] : 0) * size / 1000 + size * 90 / 1000;
        bytes memory sqs = bytes(sq.toString());
        o = bytes.concat(
            o,
            '<rect fill="#DE9F1A" x="',
            bytes(x.toString()),
            '" y="',
            bytes((y - sq).toString()),
            '" width="',
            sqs,
            '" height="',
            sqs,
            '"/>'
        );
    }

    function _footer(bytes memory p, uint256 blockNumber) private pure returns (bytes memory o) {
        o = abi.encodePacked(
            '<text class="l" x="55" y="897">BNB SMART CHAIN</text><text class="l" x="55" y="921">BLOCK ',
            _commas(blockNumber),
            '</text><text class="l" x="55" y="945">OPMIND.CHAT</text>'
        );
        bytes32 h1 = keccak256(p);
        uint256 a1 = uint256(h1);
        uint256 a2 = uint256(keccak256(abi.encodePacked(h1)));
        uint256 amber = a2 % 135;
        bytes[3] memory tones;
        for (uint256 i = 0; i < 135; i++) {
            if (i == amber) continue;
            uint256 t = ((a1 >> (255 - i)) & 1) + ((a2 >> (255 - i)) & 1);
            tones[t] = bytes.concat(
                tones[t],
                "M",
                bytes((680 + (i % 15) * 18).toString()),
                " ",
                bytes((788 + (i / 15) * 18).toString()),
                "h13v13h-13z"
            );
        }
        o = bytes.concat(
            o,
            '<path fill="#DED7C9" d="',
            tones[0],
            '"/><path fill="#B7AF9F" d="',
            tones[1],
            '"/><path fill="#16140F" d="',
            tones[2],
            '"/><rect fill="#DE9F1A" x="',
            bytes((680 + (amber % 15) * 18).toString()),
            '" y="',
            bytes((788 + (amber / 15) * 18).toString()),
            '" width="13" height="13"/></svg>'
        );
    }

    function _wrap(bytes memory s, uint256 maxU, bool mono, bytes memory w)
        private
        pure
        returns (uint256[] memory st, uint256[] memory en, uint256[] memory wd, uint256 n)
    {
        uint256 len = s.length;
        st = new uint256[](len + 1);
        en = new uint256[](len + 1);
        wd = new uint256[](len + 1);
        uint256 sp = _adv(0x20, mono, w);
        uint256 i = 0;
        while (true) {
            while (i < len && s[i] == 0x20) i++;
            if (i >= len) break;
            uint256 start = i;
            uint256 end = i;
            uint256 lw = 0;
            while (i < len) {
                uint256 j = i;
                uint256 ww = 0;
                while (j < len && s[j] != 0x20) {
                    uint256 c = _adv(uint8(s[j]), mono, w);
                    if (end == start && j > i && ww + c > maxU) break;
                    ww += c;
                    j++;
                }
                uint256 add = end == start ? ww : sp + ww;
                if (end != start && lw + add > maxU) break;
                lw += add;
                end = j;
                i = j;
                if (j < len && s[j] != 0x20) break;
                while (i < len && s[i] == 0x20) i++;
            }
            st[n] = start;
            en[n] = end;
            wd[n] = lw;
            n++;
        }
    }

    function _adv(uint8 c, bool mono, bytes memory w) private pure returns (uint256) {
        if (mono) return 600;
        if (c < 0x20 || c > 0x7e) c = 0x3f;
        uint256 k = (uint256(c) - 0x20) * 2;
        return (uint256(uint8(w[k])) << 8) | uint8(w[k + 1]);
    }

    function _data(uint256 off, uint256 len) private view returns (bytes memory b) {
        b = new bytes(len);
        address f = fonts;
        assembly ("memory-safe") {
            extcodecopy(f, add(b, 32), add(off, 1), len)
        }
    }

    function _check(bytes memory s, uint256 max) private pure {
        uint256 len = s.length;
        if (len == 0 || len > max || s[0] == 0x20 || s[len - 1] == 0x20) revert BadText();
        for (uint256 i = 0; i < len; i++) {
            uint8 c = uint8(s[i]);
            if (c < 0x20 || c > 0x7e) revert BadText();
        }
    }

    function _clean(bytes memory s) private pure returns (bytes memory) {
        for (uint256 i = 0; i < s.length; i++) {
            uint8 c = uint8(s[i]);
            if (c < 0x20) s[i] = " ";
            else if (c > 0x7e) s[i] = "?";
        }
        return s;
    }

    function _key(bytes memory s) private pure returns (bytes32) {
        bytes memory l = new bytes(s.length);
        for (uint256 i = 0; i < s.length; i++) {
            uint8 c = uint8(s[i]);
            l[i] = bytes1(c >= 0x41 && c <= 0x5a ? c + 32 : c);
        }
        return keccak256(l);
    }

    function _words(bytes memory s) private pure returns (uint256 n) {
        bool inWord;
        for (uint256 i = 0; i < s.length; i++) {
            if (s[i] == 0x20) {
                inWord = false;
            } else if (!inWord) {
                inWord = true;
                n++;
            }
        }
    }

    function _xml(bytes memory s, uint256 a, uint256 b) private pure returns (bytes memory o) {
        uint256 extra;
        for (uint256 i = a; i < b; i++) {
            bytes1 c = s[i];
            if (c == "&") extra += 4;
            else if (c == "<" || c == ">") extra += 3;
        }
        o = new bytes(b - a + extra);
        uint256 k;
        for (uint256 i = a; i < b; i++) {
            bytes1 c = s[i];
            bytes memory r = c == "&" ? bytes("&amp;") : c == "<" ? bytes("&lt;") : c == ">" ? bytes("&gt;") : bytes("");
            if (r.length == 0) {
                o[k++] = c;
            } else {
                for (uint256 j = 0; j < r.length; j++) o[k++] = r[j];
            }
        }
    }

    function _json(bytes memory s) private pure returns (bytes memory o) {
        uint256 extra;
        for (uint256 i = 0; i < s.length; i++) {
            if (s[i] == '"' || s[i] == "\\") extra++;
        }
        o = new bytes(s.length + extra);
        uint256 k;
        for (uint256 i = 0; i < s.length; i++) {
            if (s[i] == '"' || s[i] == "\\") o[k++] = "\\";
            o[k++] = s[i];
        }
    }

    function _pad4(uint256 v) private pure returns (bytes memory o) {
        o = bytes(v.toString());
        while (o.length < 4) o = bytes.concat("0", o);
    }

    function _commas(uint256 v) private pure returns (bytes memory o) {
        bytes memory d = bytes(v.toString());
        uint256 len = d.length;
        o = new bytes(len + (len - 1) / 3);
        uint256 k = o.length;
        for (uint256 i = 0; i < len; i++) {
            if (i > 0 && i % 3 == 0) o[--k] = ",";
            o[--k] = d[len - 1 - i];
        }
    }
}
