# Multilingual Synthesis & G2P Test Matrix (ZH / JA / EN)

Reference sentences for manual listening checks and G2P regression testing across Chinese, Japanese, English, and mixed-language inputs.

## 1. Basic Single-Language & Acronym Cases

| ID | Input | Language | Focus |
|---|---|---|---|
| B1 | `你好，欢迎使用SolTTS。` | ZH | Natural pausing, pronunciation clarity |
| B2 | `こんにちは、SolTTSへようこそ。` | JA | Pitch accent, intonation |
| B3 | `Hello, welcome to SolTTS.` | EN | Standard English stress and pacing |
| B4 | `我是AI助手。` | ZH | Acronym in Chinese context |
| B5 | `私はAIアシスタントです。` | JA | Acronym + katakana |

## 2. Code-Switching

### Bilingual

| ID | Input | Pair | Focus |
|---|---|---|---|
| M1 | `这个feature很不错，我们可以加进PR。` | ZH-EN | Embedded English terms |
| M2 | `今日のランチはHamburgerを食べました。` | JA-EN | Embedded English noun + Japanese verb |
| M3 | `我刚才在听《さくら》，旋律非常优美。` | ZH-JA | Japanese title inside Chinese sentence |
| M4 | `OpenAI发布了最新的model。` | ZH-EN | Proper noun + English noun |
| M5 | `駅の近くにStarbucksがあります。` | JA-EN | Brand name in Japanese sentence |

### Trilingual (ZH-JA-EN)

| ID | Input | Focus |
|---|---|---|
| T1 | `我在GitHub上看到一个日本のプロジェクト，非常Interesting。` | Rapid trilingual switching with proper nouns |
| T2 | `使用Python处理日本語のテキスト是一个Common task。` | Technical terms, Japanese particles, English nouns |
| T3 | `今天的感觉是Happy，明日も頑張りましょう，Keep going!` | Cross-language phrasing transitions |

## 3. Text Normalization & Edge Cases

### Acronyms & Proper Nouns

| ID | Input | Focus |
|---|---|---|
| A1 | `TTS, AI, LLM, GPT-4, ONNX` | Letter-by-letter vs word acronyms |
| A2 | `SolTTS, TensorFlow, PyTorch` | CamelCase proper nouns |
| A3 | `NHK, J-POP, AKB48` | Japanese acronyms and alphanumeric names |
| A4 | `USA, UK, UN` | Country/organization acronyms |

### Numbers, Dates & Units

| ID | Input | Domain | Focus |
|---|---|---|---|
| N1 | `2024年1月15日 14:30` | Date/time | ZH vs JA reading differences |
| N2 | `123,456.78元 / ￥12,800` | Currency | Grouping separators and units |
| N3 | `成功率 95.5%，增长了 3倍。` | Percent/multiples | Numeric symbols |
| N4 | `1つ、2つ、3つ、1人、2人、3人` | JA counters | Native vs Sino-Japanese counter readings |
| N5 | `第1名 / 1位 / 1番目` | Ordinals | Contextual reading |
| N6 | `3.1415926` | Decimals | Digit-by-digit continuity |

### Punctuation & Symbols

| ID | Input | Focus |
|---|---|---|
| S1 | `Hello, world!` | Standard English punctuation |
| S2 | `こんにちは、世界。` | Full-width Japanese punctuation |
| S3 | `你好……（沉默）` | Ellipsis and parenthetical pauses |
| S4 | `C++ / C# / .NET` | Programming language symbols |
| S5 | `test@example.com` | Email address reading |
| S6 | `https://github.com` | URL reading |
| S7 | `!!! ???` | Repeated punctuation handling |

## 4. Japanese G2P (OpenJTalk)

### Homographs & Context Readings

| ID | Input | Focus |
|---|---|---|
| J1 | `明日、東京へ行きます。` | 明日 (`ashita`) |
| J2 | `明日の予定を確認します。` | 明日 (`asu` / `ashita`) |
| J3 | `銀行へ行く。` | 行 (`kou` / `iku`) |
| J4 | `三日間、旅行に行った。` | 行 (`itta`) |
| J5 | `名前は山田です。` | Person/place names |
| J6 | `昨日、今日、明日` | Temporal compounds |

### Phonetics & Loanwords

| ID | Input | Focus |
|---|---|---|
| P1 | `いってきます / いらっしゃい` | Sokuon (`っ`) |
| P2 | `しんぶん / ほん / おんな` | Hatsuon (`ん`) across positions |
| P3 | `お母さん / おじいさん / クーラー` | Long vowels |
| K1 | `コンピューター / インターネット` | Long katakana loanwords |
| K2 | `スマートフォン / ログイン` | Compound loanwords |

## 5. Long Inputs & Stress Cases

| ID | Input | Focus |
|---|---|---|
| E1 | `AAAAAAAAAAAAAAAAAAAA` | Repeated ASCII characters |
| E2 | `笑笑笑笑笑笑笑笑笑笑` | Repeated CJK characters |
| E3 | `abc123def456ghi789` | Unspaced alphanumeric string |
| E4 | `这是一个非常非常非常非常非常非常长的句子，目的是为了测试在长文本输入时系统是否会崩溃或者出现语调断层。` | Long Chinese stability |
| E5 | `この文章はテスト用です。長い文章を入力しても、システムが正常に動作し続けるかどうかを確認するためのものです。` | Long Japanese stability |
| E6 | 500+ character trilingual passage | Memory and streaming stability |

## 6. Prosody & Quotation Context

| ID | Input | Focus |
|---|---|---|
| C1 | `那个人真的很“牛”。` | Quoted emphasis |
| C2 | `Wait... what?` | Ellipsis pause and rising intonation |
| C3 | `彼は「行かない」と言った。` | Japanese quotation pauses |

## Open G2P Improvements

- Single English letters (`A`, `I`) in mixed text
- Programming symbols (`C#` read as "C-sharp" instead of "C-hash")
- Japanese counter readings with larger numbers
- Intonation continuity across trilingual switches
