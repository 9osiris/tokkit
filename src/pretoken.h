#pragma once
#include <string>
#include <vector>

// split text into pre-tokens, gpt2-ish: a space sticks to the next word
// so " hello" is one piece and roundtrips exactly. contraction tails
// split off as one piece too, so "don't" is "don" + "'t", never "'" + "t"
std::vector<std::string> pretokenize(const std::string& text);
