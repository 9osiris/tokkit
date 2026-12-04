#include "pretoken.h"

#include <cctype>
#include <cstring>

// classification works on raw bytes: non-ascii bytes join word runs,
// so accented words like caf\xc3\xa9 stay in one piece
static bool is_letter(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }

static bool is_space(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::vector<std::string> pretokenize(const std::string& text) {
  std::vector<std::string> out;
  size_t i = 0;
  size_t n = text.size();
  while (i < n) {
    unsigned char c = (unsigned char)text[i];
    size_t j = i + 1;
    if (c == ' ') {
      // space attaches to the run after it, or to following whitespace
      if (j < n && is_letter((unsigned char)text[j])) {
        while (j < n && is_letter((unsigned char)text[j])) j++;
      } else if (j < n && is_digit((unsigned char)text[j])) {
        while (j < n && is_digit((unsigned char)text[j])) j++;
      } else if (j < n && !is_space((unsigned char)text[j])) {
        while (j < n && !is_space((unsigned char)text[j]) &&
               !is_letter((unsigned char)text[j]) &&
               !is_digit((unsigned char)text[j]))
          j++;
      } else {
        while (j < n && is_space((unsigned char)text[j])) j++;
      }
    } else if (is_letter(c)) {
      while (j < n && is_letter((unsigned char)text[j])) j++;
    } else if (is_digit(c)) {
      while (j < n && is_digit((unsigned char)text[j])) j++;
    } else if (is_space(c)) {
      while (j < n && is_space((unsigned char)text[j])) j++;
    } else {
      // an apostrophe plus a contraction tail is one piece: don't -> don + 't
      // only when the tail ends the word, so 'tis and 'twas stay whole
      bool contraction = false;
      if (c == '\'' && j < n) {
        static const char* tails[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (const char* tail : tails) {
          size_t len = strlen(tail);
          if (j + len > n) continue;
          bool match = true;
          for (size_t k = 0; k < len; k++) {
            if (tolower((unsigned char)text[j + k]) != (unsigned char)tail[k]) {
              match = false;
              break;
            }
          }
          if (match && (j + len == n || !is_letter((unsigned char)text[j + len]))) {
            j += len;
            contraction = true;
            break;
          }
        }
      }
      // punctuation and symbols run together until a letter, digit or space
      if (!contraction) {
        while (j < n && !is_space((unsigned char)text[j]) &&
               !is_letter((unsigned char)text[j]) &&
               !is_digit((unsigned char)text[j]))
          j++;
      }
    }
    out.push_back(text.substr(i, j - i));
    i = j;
  }
  return out;
}
