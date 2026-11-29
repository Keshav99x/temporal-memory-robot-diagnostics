// memcore: C++ core of the episodic memory (the "graph", "flat" and "bm25"
// strategies of memory.py), exposed to Python with pybind11.
//
// It must return exactly what memory.py returns: same tokenizer, same
// evidence gate, same BM25 formula in the same order of operations, and the
// same ranking with the same tie-breaks. test_memcore.py checks this on the
// fixture and on random queries. Times arrive as microseconds since the Unix
// epoch (UTC); memory.py converts its timezone-aware timestamps before calling.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Lowercase ASCII words and digits, like re.findall(r"[a-z0-9]+", text.lower()).
std::vector<std::string> tokens(const std::string& text) {
    std::vector<std::string> out;
    std::string current;
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            current.push_back(static_cast<char>(c));
        } else if (!current.empty()) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) out.push_back(current);
    return out;
}

const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "a", "an", "and", "at", "by", "did", "for", "from", "in", "is", "it", "of", "on",
        "or", "the", "to", "was", "were", "what", "when", "which", "with", "why"};
    return words;
}

struct Episode {
    std::string id, subject, action, outcome;
    std::int64_t time = 0;
    std::vector<std::pair<int, int>> counts;  // (term id, count), sorted by term id
    int length = 0;
    std::vector<int> evidence;                // evidence term ids, sorted
};

class Core {
public:
    void add(const std::string& id, const std::string& subject, const std::string& action,
             const std::string& outcome, std::int64_t time, const std::string& index_text,
             const std::string& evidence_text) {
        if (finalized_) throw std::runtime_error("memcore: add() after finalize()");
        if (position_.count(id)) throw std::invalid_argument("memcore: duplicate episode id " + id);
        Episode episode{id, subject, action, outcome, time, {}, 0, {}};
        std::unordered_map<int, int> counter;
        for (const auto& word : tokens(index_text)) {
            ++counter[term(word)];
            ++episode.length;
        }
        episode.counts.assign(counter.begin(), counter.end());
        std::sort(episode.counts.begin(), episode.counts.end());
        std::unordered_set<int> evidence;
        for (const auto& word : tokens(evidence_text)) {
            if (!stopwords().count(word)) evidence.insert(term(word));
        }
        episode.evidence.assign(evidence.begin(), evidence.end());
        std::sort(episode.evidence.begin(), episode.evidence.end());
        position_[id] = static_cast<int>(episodes_.size());
        episodes_.push_back(std::move(episode));
    }

    void finalize() {
        if (episodes_.empty()) throw std::invalid_argument("memcore: the memory requires at least one episode");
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
        // Per-subject chains, most recent first (time, then id, descending), like memory.py.
        for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) chains_[episodes_[i].subject].push_back(i);
        for (auto& [subject, chain] : chains_) {
            std::sort(chain.begin(), chain.end(), [&](int a, int b) {
                const auto& x = episodes_[a];
                const auto& y = episodes_[b];
                if (x.time != y.time) return x.time > y.time;
                return x.id > y.id;
            });
        }
        finalized_ = true;
    }

    std::vector<std::string> retrieve(const std::string& strategy, const std::string& text, const std::string& search_text,
                                      const std::optional<std::string>& subject, const std::optional<std::string>& action,
                                      const std::optional<std::string>& outcome, const std::optional<std::int64_t>& before,
                                      bool latest, int limit) const {
        if (!finalized_) throw std::runtime_error("memcore: call finalize() before retrieve()");
        if (limit < 1) throw std::invalid_argument("Limit must be positive.");
        if (strategy != "bm25" && strategy != "flat" && strategy != "graph")
            throw std::invalid_argument("memcore supports the bm25, flat and graph strategies, not " + strategy);

        std::vector<int> candidates;
        if (strategy == "bm25") {
            candidates.resize(episodes_.size());
            for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) candidates[i] = i;
        } else {
            auto keep = [&](int i) {
                const auto& e = episodes_[i];
                return (!subject || e.subject == *subject) && (!action || e.action == *action) &&
                       (!outcome || e.outcome == *outcome) && (!before || e.time < *before);
            };
            if (strategy == "graph" && subject) {
                auto chain = chains_.find(*subject);
                if (chain != chains_.end())
                    for (int i : chain->second) if (keep(i)) candidates.push_back(i);
            } else {
                for (int i = 0; i < static_cast<int>(episodes_.size()); ++i) if (keep(i)) candidates.push_back(i);
            }
            // Evidence gate: at least one shared content word with an observation.
            std::vector<int> gate;
            bool any_terms = false;
            for (const auto& word : tokens(text)) {
                if (stopwords().count(word)) continue;
                any_terms = true;
                auto found = vocabulary_.find(word);
                if (found != vocabulary_.end()) gate.push_back(found->second);
            }
            if (any_terms) {
                std::sort(gate.begin(), gate.end());
                gate.erase(std::unique(gate.begin(), gate.end()), gate.end());
                std::vector<int> passed;
                for (int i : candidates) {
                    const auto& evidence = episodes_[i].evidence;
                    bool shared = false;
                    for (int word : gate) {
                        if (std::binary_search(evidence.begin(), evidence.end(), word)) { shared = true; break; }
                    }
                    if (shared) passed.push_back(i);
                }
                candidates.swap(passed);
            }
        }

        // BM25 over the query's search text, terms in sorted string order (as Python's sorted()).
        std::vector<std::string> words = tokens(search_text);
        std::sort(words.begin(), words.end());
        words.erase(std::unique(words.begin(), words.end()), words.end());
        std::vector<int> query;
        for (const auto& word : words) {
            auto found = vocabulary_.find(word);
            if (found != vocabulary_.end()) query.push_back(found->second);
        }
        const double k1 = 1.2, b = 0.75;
        std::vector<std::pair<int, double>> scored;
        scored.reserve(candidates.size());
        for (int i : candidates) {
            const auto& e = episodes_[i];
            const double normalizer = k1 * (1 - b + b * e.length / average_length_);
            double score = 0.0;
            for (int word : query) {
                auto it = std::lower_bound(e.counts.begin(), e.counts.end(), std::make_pair(word, 0));
                if (it == e.counts.end() || it->first != word) continue;
                const double count = it->second;
                score += idf_[word] * count * (k1 + 1) / (count + normalizer);
            }
            scored.emplace_back(i, score);
        }

        const bool by_time = latest && strategy != "bm25";
        if (!by_time) {
            scored.erase(std::remove_if(scored.begin(), scored.end(), [](const auto& s) { return !(s.second > 0); }),
                         scored.end());
        }
        auto better = [&](const std::pair<int, double>& x, const std::pair<int, double>& y) {
            const auto& a = episodes_[x.first];
            const auto& c = episodes_[y.first];
            if (by_time) {
                if (a.time != c.time) return a.time > c.time;
                if (x.second != y.second) return x.second > y.second;
            } else {
                if (x.second != y.second) return x.second > y.second;
                if (a.time != c.time) return a.time > c.time;
            }
            return a.id > c.id;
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

    std::vector<Episode> episodes_;
    std::unordered_map<std::string, int> position_;
    std::unordered_map<std::string, int> vocabulary_;
    std::vector<std::string> words_;
    std::vector<double> idf_;
    std::unordered_map<std::string, std::vector<int>> chains_;
    double average_length_ = 0.0;
    bool finalized_ = false;
};

}  // namespace

PYBIND11_MODULE(_memcore, module) {
    module.doc() = "C++ core of the temporal episodic memory (graph, flat and bm25 retrieval).";
    py::class_<Core>(module, "Core")
        .def(py::init<>())
        .def("add", &Core::add, py::arg("id"), py::arg("subject"), py::arg("action"), py::arg("outcome"),
             py::arg("time_us"), py::arg("index_text"), py::arg("evidence_text"))
        .def("finalize", &Core::finalize)
        .def("retrieve", &Core::retrieve, py::arg("strategy"), py::arg("text"), py::arg("search_text"),
             py::arg("subject") = py::none(), py::arg("action") = py::none(), py::arg("outcome") = py::none(),
             py::arg("before_us") = py::none(), py::arg("latest") = false, py::arg("limit") = 3,
             py::call_guard<py::gil_scoped_release>())
        .def("__len__", &Core::size)
        .def_property_readonly("vocabulary_size", &Core::vocabulary_size);
}
