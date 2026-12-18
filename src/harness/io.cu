// Reads one fixture into host memory (see oracle/make_fixtures.py for what is written where).
#include "io.cuh"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace std;

template <typename T>
static void read_bin(const string& path, vector<T>& out, size_t count) {
    if (!filesystem::exists(path)) {
        cerr << "missing file: " << path << endl;
        exit(1);
    }
    uintmax_t expected = count * sizeof(T);
    uintmax_t actual = filesystem::file_size(path);
    if (actual != expected) {
        cerr << path << ": expected " << expected
             << " bytes, got " << actual << endl;
        exit(1);
    }
    out.resize(count);
    ifstream f(path, ios::binary);
    f.read(reinterpret_cast<char*>(out.data()), expected);
    if (!f) {
        cerr << "failed to read " << path << endl;
        exit(1);
    }
}

// key=value lines
static map<string, string> read_meta(const string& path) {
    ifstream f(path);
    if (!f.is_open()) {
        cerr << "cannot open " << path << endl;
        exit(1);
    }
    map<string, string> m;
    string line;
    while (getline(f, line)) {
        const size_t eq = line.find('=');
        if (eq == string::npos) continue;
        m[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return m;
}

static string meta_value(const map<string, string>& m, const string& key, const string& path) {
    auto it = m.find(key);
    if (it == m.end()) {
        cerr << path << ": missing key '" << key << "'" << endl;
        exit(1);
    }
    return it->second;
}

Fixture load_fixture(const string& root, const string& case_name) {
    const string case_dir  = root + "/" + case_name;
    const string meta_path = case_dir + "/meta.txt";
    const map<string, string> meta = read_meta(meta_path);

    Fixture f;
    f.K          = stoi(meta_value(meta, "K", meta_path));
    f.N          = stoi(meta_value(meta, "N", meta_path));
    f.M          = stoi(meta_value(meta, "M", meta_path));
    f.group_size = stoi(meta_value(meta, "group_size", meta_path));
    const string weights_dir = root + "/" + meta_value(meta, "weights", meta_path);

    if (f.K % f.group_size != 0 || f.K % 32 != 0) {
        cerr << meta_path << ": K=" << f.K << " must be a multiple of 32 and of group_size=" << f.group_size << endl;
        exit(1);
    }

    read_bin(case_dir    + "/A.bin",        f.A,        (size_t)f.M * f.K);
    read_bin(weights_dir + "/W.bin",        f.W,        (size_t)f.K * f.N / 2);
    read_bin(weights_dir + "/scales.bin",   f.scales,   (size_t)(f.K / f.group_size) * f.N);
    read_bin(case_dir    + "/expected.bin", f.expected, (size_t)f.M * f.N);

    return f;
}