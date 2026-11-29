// memcore: the retrieval engine of the episodic memory, exposed to Python with pybind11.
//
// Stores episodes with a per-robot time chain, applies identity and time
// filters and the evidence gate, and ranks with BM25. tmem/memory.py wraps it;
// the hybrid (dense) strategy combines these pieces in Python with sentence
// embeddings. Times are microseconds since the Unix epoch (UTC).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Calls emit(word) for each lowercase ASCII word (letters and digits); every other byte separates words.
template <typename Emit>
void each_token(const std::string& text, std::string& buffer, Emit&& emit) {
    buffer.clear();
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            buffer.push_back(static_cast<char>(c));
        } else if (!buffer.empty()) {
            emit(buffer);
            buffer.clear();
        }
    }
    if (!buffer.empty()) emit(buffer);
}

std::vector<std::string> tokens(const std::string& text) {
    std::vector<std::string> out;
    std::string buffer;
    each_token(text, buffer, [&](const std::string& word) { out.push_back(word); });
    return out;
}

const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "a", "an", "and", "at", "by", "did", "for", "from", "in", "is", "it", "of", "on",
        "or", "the", "to", "was", "were", "what", "when", "which", "with", "why"};
    return words;
}

// Content words of a text (tokens minus stopwords), sorted and unique.
std::vector<std::string> evidence_terms(const std::string& text) {
    std::vector<std::string> out;
    for (auto& word : tokens(text)) if (!stopwords().count(word)) out.push_back(std::move(word));
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct Episode {
    std::string id, subject, action, outcome;
    std::int64_t time = 0;
    std::vector<std::pair<int, int>> counts;  // (term id, count), sorted by term id
    int length = 0;
    std::vector<int> evidence;                // content-word term ids of the observations, sorted
};

using Record = std::tuple<std::string, std::string, std::string, std::string, std::int64_t, std::string, std::string>;
using Optional = std::optional<std::string>;

class Core {
public:
    // header: "subject action outcome timestamp"; text: the observations. Both are searchable;
    // only the observations count as evidence for the gate.
    void add(const std::string& id, const std::string& subject, const std::string& action, const std::string& outcome,
             std::int64_t time, const std::string& header, const std::string& text) {
        if (finalized_) throw std::runtime_error("memcore: add() after finalize()");
        if (position_.count(id)) throw std::invalid_argument("memcore: duplicate episode id " + id);
        Episode episode{id, subject, action, outcome, time, {}, 0, {}};
        std::vector<int> words;
        each_token(header, buffer_, [&](const std::string& word) { words.push_back(term(word)); });
        each_token(text, buffer_, [&](const std::string& word) {
            const int id_ = term(word);
            words.push_back(id_);
            if (!stopwords().count(word)) episode.evidence.push_back(id_);
        });
        episode.length = static_cast<int>(words.size());
        std::sort(words.begin(), words.end());
        for (std::size_t i = 0; i < words.size();) {   // run-length counts of the sorted term ids
            std::size_t j = i;
            while (j < words.size() && words[j] == words[i]) ++j;
            episode.counts.emplace_back(words[i], static_cast<int>(j - i));
            i = j;
        }
        std::sort(episode.evidence.begin(), episode.evidence.end());
        episode.evidence.erase(std::unique(episode.evidence.begin(), episode.evidence.end()), episode.evidence.end());
        position_[id] = static_cast<int>(episodes_.size());
        episodes_.push_back(std::move(episode));
    }

    // Bulk insert: one call from Python for the whole memory.
    void add_many(const std::vector<Record>& records) {
        episodes_.reserve(episodes_.size() + records.size());
        for (const auto& [id, subject, action, outcome, time, header, text] : records)
            add(id, subject, action, outcome, time, header, text);
    }

    void finalize() {
        if (episodes_.empty()) throw std::invalid_argument("The memory requires at least one episode.");
        std::vector<int> document_frequency(words_.size(), 0);
        long long total = 0;
        for (const auto& episode : episodes_) {
            total += episode.length;
            for (const auto& [word, count] : episode.counts) ++document_frequency[word];
        }
        const double n = static_cast<double>(episodes_.size());
        average_length_ = static_cast<double>(total) / n;
        idf_.assign(words_.size(), 0.0);
        for (std::size_t word = 0; word < words_.size(); ++word) {
            const double df = document_frequency[word];
            idf_[word] = std::log1p((n - df + 0.5) / (df + 0.5));
        }
        // Per-robot chains, most recent first (time, then id, descending).
        for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) chains_[episodes_[i].subject].push_back(i);
        for (auto& [subject, chain] : chains_) {
            std::sort(chain.begin(), chain.end(), [&](int a, int b) {
                if (episodes_[a].time != episodes_[b].time) return episodes_[a].time > episodes_[b].time;
                return episodes_[a].id > episodes_[b].id;
            });
        }
        finalized_ = true;
    }

    // Episodes passing the identity, action, outcome and exclusive time filters.
    std::vector<std::string> candidates(const Optional& subject, const Optional& action, const Optional& outcome,
                                        const std::optional<std::int64_t>& before) const {
        return ids(filtered("graph", subject, action, outcome, before));
    }

    // BM25 score of each listed episode for a search text.
    std::vector<double> scores(const std::string& search_text, const std::vector<std::string>& keys) const {
        const auto query = query_terms(search_text);
        std::vector<double> out;
        out.reserve(keys.size());
        for (const auto& key : keys) out.push_back(score(index_of(key), query));
        return out;
    }

    // For each listed episode: does an observation share a content word with the text?
    std::vector<bool> lexical(const std::string& text, const std::vector<std::string>& keys) const {
        const auto gate = gate_terms(text).second;
        std::vector<bool> out;
        out.reserve(keys.size());
        for (const auto& key : keys) out.push_back(shares(index_of(key), gate));
        return out;
    }

    std::vector<std::string> retrieve(const std::string& strategy, const std::string& text, const std::string& search_text,
                                      const Optional& subject, const Optional& action, const Optional& outcome,
                                      const std::optional<std::int64_t>& before, bool latest, int limit) const {
        if (!finalized_) throw std::runtime_error("memcore: call finalize() before retrieve()");
        if (limit < 1) throw std::invalid_argument("Limit must be positive.");
        if (strategy != "bm25" && strategy != "flat" && strategy != "graph")
            throw std::invalid_argument("memcore supports the bm25, flat and graph strategies, not " + strategy);

        std::vector<int> found;
        if (strategy == "bm25") {
            found.resize(episodes_.size());
            for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) found[i] = i;
        } else {
            found = filtered(strategy, subject, action, outcome, before);
            const auto [any_terms, gate] = gate_terms(text);
            if (any_terms) {
                std::vector<int> passed;
                for (int i : found) if (shares(i, gate)) passed.push_back(i);
                found.swap(passed);
            }
        }

        const auto query = query_terms(search_text);
        std::vector<std::pair<int, double>> scored;
        scored.reserve(found.size());
        for (int i : found) scored.emplace_back(i, score(i, query));
        const bool by_time = latest && strategy != "bm25";
        if (!by_time)
            scored.erase(std::remove_if(scored.begin(), scored.end(), [](const auto& s) { return !(s.second > 0); }), scored.end());
        auto better = [&](const std::pair<int, double>& x, const std::pair<int, double>& y) {
            const auto& a = episodes_[x.first];
            const auto& b = episodes_[y.first];
            if (by_time) {
                if (a.time != b.time) return a.time > b.time;
                if (x.second != y.second) return x.second > y.second;
            } else {
                if (x.second != y.second) return x.second > y.second;
                if (a.time != b.time) return a.time > b.time;
            }
            return a.id > b.id;
        };
        const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(limit), scored.size());
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(), better);
        std::vector<std::string> out;
        out.reserve(keep);
        for (std::size_t i = 0; i < keep; ++i) out.push_back(episodes_[scored[i].first].id);
        return out;
    }

    std::size_t size() const { return episodes_.size(); }
    std::size_t vocabulary_size() const { return words_.size(); }

private:
    int term(const std::string& word) {
        auto found = vocabulary_.find(word);
        if (found != vocabulary_.end()) return found->second;
        const int id = static_cast<int>(words_.size());
        vocabulary_.emplace(word, id);
        words_.push_back(word);
        return id;
    }

    int index_of(const std::string& key) const {
        auto found = position_.find(key);
        if (found == position_.end()) throw std::invalid_argument("memcore: unknown episode " + key);
        return found->second;
    }

    std::vector<std::string> ids(const std::vector<int>& indices) const {
        std::vector<std::string> out;
        out.reserve(indices.size());
        for (int i : indices) out.push_back(episodes_[i].id);
        return out;
    }

    std::vector<int> filtered(const std::string& strategy, const Optional& subject, const Optional& action,
                              const Optional& outcome, const std::optional<std::int64_t>& before) const {
        auto keep = [&](int i) {
            const auto& e = episodes_[i];
            return (!subject || e.subject == *subject) && (!action || e.action == *action) &&
                   (!outcome || e.outcome == *outcome) && (!before || e.time < *before);
        };
        std::vector<int> out;
        if (strategy == "graph" && subject) {      // walk the robot's own chain
            auto chain = chains_.find(*subject);
            if (chain != chains_.end())
                for (int i : chain->second) if (keep(i)) out.push_back(i);
        } else {                                    // row scan (the "flat" control)
            for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) if (keep(i)) out.push_back(i);
        }
        return out;
    }

    // (does the text have content words?, their term ids known to the memory)
    std::pair<bool, std::vector<int>> gate_terms(const std::string& text) const {
        const auto words = evidence_terms(text);
        std::vector<int> known;
        for (const auto& word : words) {
            auto found = vocabulary_.find(word);
            if (found != vocabulary_.end()) known.push_back(found->second);
        }
        std::sort(known.begin(), known.end());
        return {!words.empty(), known};
    }

    bool shares(int i, const std::vector<int>& gate) const {
        const auto& evidence = episodes_[i].evidence;
        for (int word : gate) if (std::binary_search(evidence.begin(), evidence.end(), word)) return true;
        return false;
    }

    // Query terms in sorted string order (the order of summation matters for exact ties).
    std::vector<int> query_terms(const std::string& search_text) const {
        std::vector<std::string> words = tokens(search_text);
        std::sort(words.begin(), words.end());
        words.erase(std::unique(words.begin(), words.end()), words.end());
        std::vector<int> out;
        for (const auto& word : words) {
            auto found = vocabulary_.find(word);
            if (found != vocabulary_.end()) out.push_back(found->second);
        }
        return out;
    }

    double score(int i, const std::vector<int>& query) const {
        static constexpr double k1 = 1.2, b = 0.75;
        const auto& e = episodes_[i];
        const double normalizer = k1 * (1 - b + b * e.length / average_length_);
        double total = 0.0;
        for (int word : query) {
            auto it = std::lower_bound(e.counts.begin(), e.counts.end(), std::make_pair(word, 0));
            if (it == e.counts.end() || it->first != word) continue;
            const double count = it->second;
            total += idf_[word] * count * (k1 + 1) / (count + normalizer);
        }
        return total;
    }

    std::vector<Episode> episodes_;
    std::unordered_map<std::string, int> position_;
    std::unordered_map<std::string, int> vocabulary_;
    std::vector<std::string> words_;
    std::vector<double> idf_;
    std::unordered_map<std::string, std::vector<int>> chains_;
    std::string buffer_;
    double average_length_ = 0.0;
    bool finalized_ = false;
};

}  // namespace

PYBIND11_MODULE(_memcore, module) {
    module.doc() = "Retrieval engine of the temporal episodic memory (filters, time chains, evidence gate, BM25).";
    module.def("tokens", &tokens, py::arg("text"), "Lowercase ASCII word tokens.");
    module.def("evidence_terms", &evidence_terms, py::arg("text"), "Content words (no stopwords), sorted and unique.");
    py::class_<Core>(module, "Core")
        .def(py::init<>())
        .def("add", &Core::add, py::arg("id"), py::arg("subject"), py::arg("action"), py::arg("outcome"),
             py::arg("time_us"), py::arg("header"), py::arg("text"))
        .def("add_many", &Core::add_many, py::arg("records"))
        .def("finalize", &Core::finalize)
        .def("candidates", &Core::candidates, py::arg("subject") = py::none(), py::arg("action") = py::none(),
             py::arg("outcome") = py::none(), py::arg("before_us") = py::none())
        .def("scores", &Core::scores, py::arg("search_text"), py::arg("keys"))
        .def("lexical", &Core::lexical, py::arg("text"), py::arg("keys"))
        .def("retrieve", &Core::retrieve, py::arg("strategy"), py::arg("text"), py::arg("search_text"),
             py::arg("subject") = py::none(), py::arg("action") = py::none(), py::arg("outcome") = py::none(),
             py::arg("before_us") = py::none(), py::arg("latest") = false, py::arg("limit") = 3,
             py::call_guard<py::gil_scoped_release>())
        .def("__len__", &Core::size)
        .def_property_readonly("vocabulary_size", &Core::vocabulary_size);
}
