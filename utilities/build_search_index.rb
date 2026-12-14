#!/usr/bin/env ruby
# frozen_string_literal: true

# Builds the full-text passage search index (Pagefind) from the transcript CSVs. Ruby only: no Node.
#
# Pagefind's command line indexes HTML files, so each passage is written as a tiny HTML file into a
# staging folder (.cache/passages/, rebuilt every run) and the standalone `pagefind` binary is run over it.
# The binary is found, in order, at:
#   1. $PAGEFIND_BIN
#   2. the platform build of the `jekyll-pagefind` gem (bundled in assets/<os-arch>/; the gem is in the
#      Gemfile with `require: false`, so it is only a carrier for the binary and never hooks into a build)
#   3. `pagefind` on PATH (Homebrew, cargo, a GitHub release download)
#
# One record per passage. A result links to its line in the interview, which the search page builds from the
# record's meta: items/<interview>.html?line=<interview><row>   (read by transcript-js.html)
#
# Output goes to ONE place, <site>/pagefind (default _site/pagefind), and Jekyll leaves it alone
# (`keep_files: [pagefind]` in _config.yml). The folder is emptied first, since Pagefind never removes old
# fragments, so writing over a previous index piles up stale files.
#
# It also writes <site>/pagefind/context/<objectid>.json, the whole interview as [speaker, time, text] rows.
#
# Filters per passage: theme (the coded tags), interview, spot (which twentieth of the interview, "00".."19").
#
# The index is skipped when nothing it depends on has changed (a hash of the transcripts, metadata and
# this script is kept in .cache/search-index.hash).
#
#   ruby utilities/build_search_index.rb [--force] [--site=_site] [--out=_site/pagefind]

require 'cgi'
require 'csv'
require 'digest'
require 'fileutils'
require 'json'
require 'open3'
require 'rbconfig'
require 'yaml'

ARGS = ARGV.to_h { |a| k, v = a.sub(/\A--/, '').split('=', 2); [k, v || true] }
SITE = ARGS['site'] || '_site'
OUT = File.expand_path(ARGS['out'] || File.join(SITE, 'pagefind'))
STAGE = '.cache/passages'
HASH_FILE = '.cache/search-index.hash'
TRANSCRIPTS = '_data/transcripts'
# the metadata CSV is the one named by `metadata:` in _config.yml (as in CollectionBuilder)
METADATA = "_data/#{YAML.safe_load(File.read('_config.yml'), aliases: true)['metadata']}.csv"
SPOTS = 20
MIN_WORDS = 5 # "Yes." / "Uh-huh." make poor search results
STARTED = Process.clock_gettime(Process::CLOCK_MONOTONIC)

def read_csv(path)
  CSV.read(path, headers: true, encoding: 'bom|utf-8').map(&:to_h)
end

def pagefind_binary
  return ENV['PAGEFIND_BIN'] if ENV['PAGEFIND_BIN'] && !ENV['PAGEFIND_BIN'].empty?

  begin
    root = Gem::Specification.find_by_name('jekyll-pagefind').gem_dir
    arm = RbConfig::CONFIG['host_cpu'] =~ /arm64|aarch64/i
    dir, exe = case RbConfig::CONFIG['host_os']
               when /darwin|mac os/i then [arm ? 'macos-arm64' : 'macos-x64', 'pagefind']
               when /linux/i then [arm ? 'linux-arm64' : 'linux-x64', 'pagefind']
               when /mswin|msys|mingw|cygwin/i then [arm ? 'windows-arm64' : 'windows-x64', 'pagefind.exe']
               end
    path = dir && File.join(root, 'assets', dir, exe)
    if path && File.exist?(path)
      File.chmod(0o755, path) unless File.executable?(path) || exe.end_with?('.exe')
      return path
    end
  rescue Gem::MissingSpecError
    nil
  end

  exe = RbConfig::CONFIG['host_os'] =~ /mswin|msys|mingw|cygwin/i ? 'pagefind.exe' : 'pagefind'
  ENV['PATH'].to_s.split(File::PATH_SEPARATOR).map { |d| File.join(d, exe) }.find { |p| File.executable?(p) }
end

def esc(value)
  CGI.escapeHTML(value.to_s)
end

# ---- skip when nothing changed ----
meta_rows = read_csv(METADATA).to_h { |r| [r['objectid'], r] }
transcripts = Dir.children(TRANSCRIPTS).select { |f| f.end_with?('.csv') }.sort
digest = Digest::SHA1.new
digest << File.binread(__FILE__) << File.binread(METADATA)
transcripts.each { |f| digest << File.binread(File.join(TRANSCRIPTS, f)) }
digest << OUT # the hash is kept per output folder, so a build elsewhere (--out) never marks this one up to date
digest = digest.hexdigest
if !ARGS['force'] && File.exist?(File.join(OUT, 'pagefind.js')) && File.exist?(HASH_FILE) && File.read(HASH_FILE) == digest
  puts "Search index is up to date (#{OUT}). Use --force to rebuild."
  exit 0
end

bin = pagefind_binary
abort 'No pagefind binary found. Run `bundle install` (the jekyll-pagefind gem carries one), install pagefind, or set PAGEFIND_BIN.' unless bin

# ---- stage one HTML file per passage ----
FileUtils.rm_rf(STAGE)
FileUtils.rm_rf(OUT)
FileUtils.mkdir_p(File.join(OUT, 'context'))
count = 0
skipped = 0
transcripts.each do |file|
  id = File.basename(file, '.csv')
  m = meta_rows[id] || {}
  rows = read_csv(File.join(TRANSCRIPTS, file))
  title = m['title'].to_s.empty? ? id : m['title']
  year = m['date'].to_s[0, 4]
  dir = File.join(STAGE, id)
  FileUtils.mkdir_p(dir)
  last_speaker = ''
  context = []
  rows.each_with_index do |r, i|
    text = r['words'].to_s.strip
    speaker = r['speaker'].to_s.sub(/:\z/, '').strip
    speaker = last_speaker if speaker.empty?
    last_speaker = speaker unless r['speaker'].to_s.empty?
    context << [speaker, r['timestamp'].to_s, text]
    if text.split.size < MIN_WORDS
      skipped += 1
      next
    end
    themes = r['tags'].to_s.split(';').map(&:strip).reject(&:empty?)
    spot = format('%02d', [SPOTS - 1, (i.to_f / rows.size * SPOTS).floor].min)
    meta = { 'interview_title' => title, 'speaker' => speaker, 'timestamp' => r['timestamp'].to_s, 'interview' => id,
             'row' => i.to_s, 'year' => year, 'themes' => themes.join(';'), 'text' => nil }
    filters = { 'theme' => themes, 'interview' => [title], 'spot' => [spot] }

    # Filters and meta are read from attributes, never from text, so they stay out of the searchable
    # content and values with commas ("Troy, Montana") survive intact.
    body = +%(<!doctype html><html lang="en"><body data-pagefind-body>)
    body << %(<p data-pagefind-meta="text">#{esc(text)}</p>)
    meta.each { |k, v| body << %(<i hidden data-pagefind-meta="#{k}[data-v]" data-v="#{esc(v)}"></i>) unless v.nil? }
    filters.each { |k, vals| vals.each { |v| body << %(<i hidden data-pagefind-filter="#{k}[data-v]" data-v="#{esc(v)}"></i>) } }
    body << '</body></html>'
    File.write(File.join(dir, "#{i}.html"), body)
    count += 1
  end
  File.write(File.join(OUT, 'context', "#{id}.json"), JSON.generate('title' => title, 'year' => year, 'rows' => context))
end

# ---- index ----
# The binary writes its own files into OUT; context/ was written first, so empty only what it replaces.
out, status = Open3.capture2e(bin, '--site', STAGE, '--output-path', OUT, '--force-language', 'en', '--quiet')
abort "pagefind failed:\n#{out}" unless status.success?

FileUtils.mkdir_p(File.dirname(HASH_FILE))
File.write(HASH_FILE, digest)
puts format('Indexed %<n>d passages (%<s>d too short) -> %<out>s in %<t>.1fs', n: count, s: skipped, out: OUT,
                                                                                   t: Process.clock_gettime(Process::CLOCK_MONOTONIC) - STARTED)
