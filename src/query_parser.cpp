#include "mkdb/query.hpp"
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <vector>

namespace mkdb {

namespace {

enum class TokKind { Ident, Number, String, Sym, Op, LParen, RParen, Comma, Star, Slash, Plus, Minus, Eof };

struct Token {
    TokKind kind;
    std::string text;
};

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::vector<Token> tokenize(const std::string& input) {
    std::vector<Token> toks;
    size_t i = 0, n = input.size();
    while (i < n) {
        char c = input[i];
        if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }
        if (c == ';') { ++i; continue; }
        if (c == '(') { toks.push_back({TokKind::LParen, "("}); ++i; continue; }
        if (c == ')') { toks.push_back({TokKind::RParen, ")"}); ++i; continue; }
        if (c == ',') { toks.push_back({TokKind::Comma, ","}); ++i; continue; }
        if (c == '*') { toks.push_back({TokKind::Star, "*"}); ++i; continue; }
        if (c == '/') { toks.push_back({TokKind::Slash, "/"}); ++i; continue; }
        if (c == '+') { toks.push_back({TokKind::Plus, "+"}); ++i; continue; }
        if (c == '-') {
            // Distinguish negative number literal vs minus operator
            if (i + 1 < n && std::isdigit(static_cast<unsigned char>(input[i + 1]))) {
                size_t s = i++;
                while (i < n && (std::isdigit(static_cast<unsigned char>(input[i])) || input[i] == '.' ||
                                 input[i] == 'e' || input[i] == 'E' || input[i] == 'm' || input[i] == 's' ||
                                 input[i] == 'h' || input[i] == 'u' || input[i] == 'n')) ++i;
                toks.push_back({TokKind::Number, input.substr(s, i - s)});
                continue;
            }
            toks.push_back({TokKind::Minus, "-"}); ++i; continue;
        }
        if (c == '\'' || c == '"') {
            char q = c; ++i;
            size_t s = i;
            while (i < n && input[i] != q) ++i;
            toks.push_back({TokKind::String, input.substr(s, i - s)});
            if (i < n) ++i;
            continue;
        }
        if (c == '`' && i + 1 < n) {
            ++i;
            size_t s = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(input[i])) || input[i] == '_')) ++i;
            toks.push_back({TokKind::String, input.substr(s, i - s)});
            continue;
        }
        if (c == '=' || c == '!' || c == '<' || c == '>') {
            std::string op(1, c);
            ++i;
            if (i < n && (input[i] == '=' || (c == '<' && input[i] == '>'))) {
                op.push_back(input[i++]);
            }
            toks.push_back({TokKind::Op, op});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            size_t s = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(input[i])) || input[i] == '.')) ++i;
            toks.push_back({TokKind::Number, input.substr(s, i - s)});
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t s = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(input[i])) || input[i] == '_')) ++i;
            toks.push_back({TokKind::Ident, input.substr(s, i - s)});
            continue;
        }
        throw std::invalid_argument(std::string("Unexpected character in query: ") + c);
    }
    toks.push_back({TokKind::Eof, ""});
    return toks;
}

class Parser {
public:
    explicit Parser(const std::vector<Token>& t) : toks_(t) {}

    QueryPlan parse() {
        QueryPlan plan;
        if (is_kw("EXPLAIN")) {
            plan.explain = true;
            eat();
        }
        // Check compact q-style shorthand:
        //   aj trades quotes [where ...]
        //   vwap trades [where ...]
        //   ohlcv 1m trades [where ...]
        if (is_kw("AJ")) {
            eat();
            plan.is_aj = true;
            plan.table_name = expect_ident();
            plan.right_table = expect_ident();
            plan.items.push_back({AggFunc::AjStats, "", "aj", 0.0, 0});
            parse_clauses(plan);
            return plan;
        }
        if (is_kw("VWAP")) {
            eat();
            plan.table_name = expect_ident();
            plan.items.push_back({AggFunc::Vwap, "", "vwap", 0.0, 0});
            parse_clauses(plan);
            return plan;
        }
        if (is_kw("RVWAP")) {
            eat();
            int64_t win = std::stoll(expect(TokKind::Number).text);
            plan.table_name = expect_ident();
            plan.items.push_back({AggFunc::RollingVwap, "", "rolling_vwap", 0.0, win});
            parse_clauses(plan);
            return plan;
        }
        if (is_kw("EMA")) {
            eat();
            double alpha = std::stod(expect(TokKind::Number).text);
            plan.table_name = expect_ident();
            plan.items.push_back({AggFunc::Ema, "price", "ema", alpha, 0});
            parse_clauses(plan);
            return plan;
        }
        if (is_kw("OHLCV")) {
            eat();
            std::string dur = eat().text;
            plan.table_name = expect_ident();
            plan.items.push_back({AggFunc::Ohlcv, "", "ohlcv", 0.0, parse_duration_ns(dur)});
            parse_clauses(plan);
            return plan;
        }

        if (!is_kw("SELECT")) {
            throw std::invalid_argument("Expected SELECT (or shorthand: aj, vwap, rvwap, ema, ohlcv)");
        }
        eat(); // SELECT

        // Parse select list
        while (true) {
            plan.items.push_back(parse_select_item());
            if (peek().kind == TokKind::Comma) { eat(); continue; }
            break;
        }

        // Allow optional kdb+/q-style BY clause BEFORE FROM (e.g. SELECT ohlcv(5m) BY sym FROM trades)
        if (is_kw("BY")) {
            eat();
            plan.by_col = expect_ident();
        }

        if (!is_kw("FROM")) {
            throw std::invalid_argument("Expected FROM clause");
        }
        eat(); // FROM

        if (is_kw("AJ")) {
            eat();
            expect(TokKind::LParen);
            plan.is_aj = true;
            plan.table_name = expect_ident();
            expect(TokKind::Comma);
            plan.right_table = expect_ident();
            if (peek().kind == TokKind::Comma) {
                eat();
                plan.aj_tolerance_ns = parse_duration_ns(eat().text);
            }
            expect(TokKind::RParen);
        } else {
            plan.table_name = expect_ident();
        }

        parse_clauses(plan);
        return plan;
    }

private:
    const std::vector<Token>& toks_;
    size_t pos_ = 0;

    const Token& peek(size_t off = 0) const {
        size_t idx = std::min(pos_ + off, toks_.size() - 1);
        return toks_[idx];
    }
    const Token& eat() {
        const Token& t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }
    bool is_kw(const char* kw) const {
        return peek().kind == TokKind::Ident && upper(peek().text) == kw;
    }
    const Token& expect(TokKind k) {
        if (peek().kind != k) throw std::invalid_argument("Unexpected token: '" + peek().text + "'");
        return eat();
    }
    std::string expect_ident() {
        if (peek().kind != TokKind::Ident) {
            throw std::invalid_argument("Expected identifier, got '" + peek().text + "'");
        }
        return eat().text;
    }

    SelectItem parse_select_item() {
        SelectItem it;
        if (peek().kind == TokKind::Star) {
            eat();
            it.func = AggFunc::Count;
            it.alias = "count";
            return it;
        }
        std::string fn = upper(expect_ident());
        if (peek().kind != TokKind::LParen) {
            // Bare keyword alias
            if (fn == "VWAP") { it.func = AggFunc::Vwap; it.alias = "vwap"; }
            else if (fn == "COUNT") { it.func = AggFunc::Count; it.alias = "count"; }
            else throw std::invalid_argument("Expected function call in SELECT list: " + fn);
            parse_optional_alias(it);
            return it;
        }
        eat(); // '('

        if (fn == "COUNT") {
            if (peek().kind == TokKind::Star) eat();
            else if (peek().kind == TokKind::Ident) eat();
            expect(TokKind::RParen);
            it.func = AggFunc::Count;
            it.alias = "count";
        } else if (fn == "SUM") {
            // Special fused VWAP pattern: sum(price * volume) / sum(volume)
            std::string col = expect_ident();
            if (peek().kind == TokKind::Star) {
                eat();
                std::string col2 = expect_ident();
                expect(TokKind::RParen);
                if (peek().kind == TokKind::Slash) {
                    eat();
                    if (!is_kw("SUM")) throw std::invalid_argument("Expected sum(volume) after '/'");
                    eat();
                    expect(TokKind::LParen);
                    (void)expect_ident();
                    expect(TokKind::RParen);
                    it.func = AggFunc::Vwap;
                    it.alias = "vwap";
                } else {
                    it.func = AggFunc::Vwap;
                    it.alias = "pv_sum";
                    it.col = col + "*" + col2;
                }
            } else {
                expect(TokKind::RParen);
                it.func = AggFunc::Sum;
                it.col = col;
                it.alias = "sum_" + col;
            }
        } else if (fn == "MIN") {
            it.col = expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::Min;
            it.alias = "min_" + it.col;
        } else if (fn == "MAX") {
            it.col = expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::Max;
            it.alias = "max_" + it.col;
        } else if (fn == "AVG" || fn == "MEAN") {
            it.col = expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::Avg;
            it.alias = "avg_" + it.col;
        } else if (fn == "STDDEV" || fn == "STD") {
            it.col = expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::Stddev;
            it.alias = "std_" + it.col;
        } else if (fn == "TWAP") {
            if (peek().kind != TokKind::RParen) (void)expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::Twap;
            it.alias = "twap";
        } else if (fn == "VWAP") {
            if (peek().kind != TokKind::RParen) {
                it.col = expect_ident();
                if (peek().kind == TokKind::Comma) { eat(); (void)expect_ident(); }
            }
            expect(TokKind::RParen);
            it.func = AggFunc::Vwap;
            it.alias = "vwap";
        } else if (fn == "ROLLING_VWAP" || fn == "RVWAP") {
            std::string arg = eat().text;
            expect(TokKind::RParen);
            bool has_unit = false;
            for (char c : arg) if (std::isalpha(static_cast<unsigned char>(c))) has_unit = true;
            if (has_unit) {
                it.func = AggFunc::RollingVwapTime;
                it.param_i64 = parse_duration_ns(arg);
                it.alias = "rolling_vwap_" + arg;
            } else {
                it.func = AggFunc::RollingVwap;
                it.param_i64 = std::stoll(arg);
                it.alias = "rolling_vwap_" + arg;
            }
        } else if (fn == "EMA") {
            it.param_f64 = std::stod(expect(TokKind::Number).text);
            if (peek().kind == TokKind::Comma) { eat(); it.col = expect_ident(); }
            else it.col = "price";
            expect(TokKind::RParen);
            it.func = AggFunc::Ema;
            it.alias = "ema";
        } else if (fn == "OHLCV") {
            std::string dur = eat().text;
            expect(TokKind::RParen);
            it.func = AggFunc::Ohlcv;
            it.param_i64 = parse_duration_ns(dur);
            it.alias = "ohlcv_" + dur;
        } else if (fn == "AJ") {
            it.col = expect_ident();
            expect(TokKind::Comma);
            std::string rhs = expect_ident();
            expect(TokKind::RParen);
            it.func = AggFunc::AjStats;
            it.alias = "aj_" + rhs;
        } else if (fn == "AVG_MID") {
            expect(TokKind::RParen);
            it.func = AggFunc::AvgMid;
            it.alias = "avg_mid";
        } else if (fn == "AVG_SPREAD") {
            expect(TokKind::RParen);
            it.func = AggFunc::AvgSpread;
            it.alias = "avg_spread";
        } else if (fn == "AVG_EFF_HALF") {
            expect(TokKind::RParen);
            it.func = AggFunc::AvgEffHalf;
            it.alias = "avg_eff_half";
        } else {
            throw std::invalid_argument("Unsupported function: " + fn);
        }

        parse_optional_alias(it);
        return it;
    }

    void parse_optional_alias(SelectItem& it) {
        if (is_kw("AS")) {
            eat();
            it.alias = expect_ident();
        }
    }

    void parse_clauses(QueryPlan& plan) {
        while (peek().kind != TokKind::Eof) {
            if (is_kw("WHERE")) {
                eat();
                std::vector<Predicate> cur_and;
                while (true) {
                    cur_and.push_back(parse_predicate());
                    if (is_kw("AND")) { eat(); continue; }
                    if (is_kw("OR")) {
                        eat();
                        plan.where_or.push_back(std::move(cur_and));
                        cur_and.clear();
                        continue;
                    }
                    break;
                }
                if (plan.where_or.empty()) {
                    plan.where = std::move(cur_and);
                } else {
                    plan.where_or.push_back(std::move(cur_and));
                }
            } else if (is_kw("BY") || is_kw("GROUP")) {
                if (is_kw("GROUP")) { eat(); if (!is_kw("BY")) throw std::invalid_argument("Expected BY after GROUP"); }
                eat();
                plan.by_col = expect_ident();
            } else if (is_kw("LIMIT")) {
                eat();
                plan.limit = static_cast<size_t>(std::stoull(expect(TokKind::Number).text));
            } else {
                throw std::invalid_argument("Unexpected clause token: '" + peek().text + "'");
            }
        }
    }

    Predicate parse_predicate() {
        Predicate p;
        p.col = expect_ident();
        if (is_kw("BETWEEN")) {
            eat();
            p.kind = Predicate::Kind::Between;
            p.num_val = std::stod(expect(TokKind::Number).text);
            if (!is_kw("AND")) throw std::invalid_argument("Expected AND in BETWEEN predicate");
            eat();
            p.num_hi = std::stod(expect(TokKind::Number).text);
            return p;
        }
        if (is_kw("IN")) {
            eat();
            p.kind = Predicate::Kind::InList;
            p.is_str = true;
            expect(TokKind::LParen);
            while (true) {
                Token t = eat();
                if (t.kind != TokKind::String && t.kind != TokKind::Ident) {
                    throw std::invalid_argument("Expected string ticker in IN (...)");
                }
                p.str_list.push_back(t.text);
                if (peek().kind == TokKind::Comma) { eat(); continue; }
                break;
            }
            expect(TokKind::RParen);
            return p;
        }
        Token op = expect(TokKind::Op);
        if (op.text == "=" || op.text == "==") p.op = CmpOp::Eq;
        else if (op.text == "!=" || op.text == "<>") p.op = CmpOp::Ne;
        else if (op.text == "<")  p.op = CmpOp::Lt;
        else if (op.text == "<=") p.op = CmpOp::Le;
        else if (op.text == ">")  p.op = CmpOp::Gt;
        else if (op.text == ">=") p.op = CmpOp::Ge;
        else throw std::invalid_argument("Unknown comparison operator: " + op.text);

        if (peek().kind == TokKind::String) {
            p.is_str = true;
            p.str_val = eat().text;
        } else if (peek().kind == TokKind::Number) {
            p.is_str = false;
            p.num_val = std::stod(eat().text);
        } else {
            p.is_str = true;
            p.str_val = eat().text;
        }
        return p;
    }
};

} // namespace

int64_t parse_duration_ns(const std::string& s) {
    if (s.empty()) throw std::invalid_argument("Empty duration");
    size_t i = 0;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.')) ++i;
    double val = std::stod(s.substr(0, i));
    std::string unit = s.substr(i);
    for (char& c : unit) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (unit == "ns") return static_cast<int64_t>(val);
    if (unit == "us") return static_cast<int64_t>(val * 1e3);
    if (unit == "ms") return static_cast<int64_t>(val * 1e6);
    if (unit == "s" || unit.empty()) return static_cast<int64_t>(val * 1e9);
    if (unit == "m")  return static_cast<int64_t>(val * 60.0 * 1e9);
    if (unit == "h")  return static_cast<int64_t>(val * 3600.0 * 1e9);
    throw std::invalid_argument("Unknown duration unit: " + unit);
}

QueryPlan parse_query(const std::string& sql) {
    auto toks = tokenize(sql);
    Parser p(toks);
    return p.parse();
}

} // namespace mkdb
