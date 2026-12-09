# frozen_string_literal: true

###############################################################################
# TASK: ohd:status
#
# What this collection has, which features are on, and how to turn on the rest.
# Reads _data/ only (and _site/pagefind for the search index); changes nothing.
#
#   rake ohd:status
#
# Every optional layer is a spreadsheet in _data/ that can be written by hand or drafted
# with Transcript Prep (tools/transcript-prep/, needs an AI service) or the Claude Code
# skills (.claude/skills/, a Claude subscription, no API key). A layer is on once its file
# exists (see _plugins/feature_switches.rb); _data/theme.yml can turn it off.
###############################################################################

require 'csv'
require 'yaml'

module OhdStatus
  module_function

  def csv(path)
    return nil unless File.exist?(path)

    CSV.read(path, headers: true, encoding: 'bom|utf-8').map(&:to_h)
  rescue CSV::MalformedCSVError => e
    warn "  ! #{path} could not be read: #{e.message}"
    []
  end

  def yaml(path)
    File.exist?(path) ? (YAML.safe_load(File.read(path), aliases: true) || {}) : {}
  end

  def blank?(value)
    value.nil? || value.to_s.strip.empty?
  end

  def plural(count, word)
    "#{count} #{word}#{count == 1 ? '' : 's'}"
  end

  def line(state, name, detail)
    mark = { on: '[on] ', off: '[off]', part: '[part]', none: '[ -- ]' }[state]
    puts format('  %-6s %-18s %s', mark, name, detail)
  end

  def hint(text)
    puts "                            #{text}"
  end

  def run
    config = yaml('_config.yml')
    theme = yaml('_data/theme.yml')
    metadata_name = config['metadata'].to_s
    metadata = csv("_data/#{metadata_name}.csv") || []
    transcripts = Dir.glob('_data/transcripts/*.csv').sort.to_h { |f| [File.basename(f, '.csv'), csv(f)] }
    count = transcripts.size

    puts
    puts "Oral History as Data: #{config['title'] || 'this collection'}"
    puts
    puts 'Core (no AI involved)'
    line(metadata.empty? ? :off : :on, 'Metadata', "_data/#{metadata_name}.csv: #{plural(metadata.size, 'item')}")
    line(count.zero? ? :off : :on, 'Transcripts', "_data/transcripts/: #{plural(count, 'interview')}")
    if count.zero?
      hint 'Convert .docx/.pdf/.txt/.vtt/.srt to CSV: Transcript Prep step 1 (no AI) or the ohd-transcripts skill'
    end
    long = transcripts.sum do |_, rows|
      (rows || []).count { |r| r['words'].to_s.split.size > 230 }
    end
    hint "#{plural(long, 'paragraph')} over 230 words: the ohd-split skill or Transcript Prep can cut them (by rule, no AI)" if long.positive?

    search_on = theme['passage-search'] != false
    built = File.exist?('_site/pagefind/pagefind.js')
    if !search_on
      line(:off, 'Search', 'turned off (passage-search: false in theme.yml)')
    else
      line(built ? :on : :part, 'Search', built ? 'index built in _site/pagefind' : 'on, index not built here yet')
      hint 'Run `rake search_index` (the GitHub Actions build does this for you)' unless built
    end

    puts
    puts 'Optional layers (write by hand, or draft with Transcript Prep / Claude Code skills and review)'

    # Themes
    filters = csv('_data/filters.csv') || []
    all_tags = theme['themes-tags'].to_s.strip.downcase == 'all'
    tagged = transcripts.count { |_, rows| (rows || []).any? { |r| !blank?(r['tags']) } }
    if theme['themes-page'] == false
      line(:off, 'Themes', 'turned off (themes-page: false in theme.yml)')
    elsif filters.empty? && !all_tags
      line(:off, 'Themes', 'no _data/filters.csv')
      hint 'List 10-20 themes in _data/filters.csv (tag,description) and tag transcript lines;'
      hint 'or draft them with the ohd-transcripts skill or Transcript Prep'
    else
      state = tagged == count ? :on : :part
      line(state, 'Themes', "#{plural(filters.size, 'theme')}; #{tagged} of #{count} interviews tagged")
    end
    made_with(theme, 'themes-made-with') unless filters.empty?

    # Transcript Index (the Index tab)
    indexed = transcripts.keys.count { |id| File.exist?("_data/indexes/#{id}.csv") }
    if indexed.zero?
      line(:off, 'Transcript Index', 'no _data/indexes/<objectid>.csv files')
      hint 'One CSV per interview (time,title,description,line), by hand or with the ohd-index skill / Transcript Prep'
    else
      line(indexed == count ? :on : :part, 'Transcript Index', "#{indexed} of #{count} interviews have an Index tab")
      made_with(theme, 'transcript-index-made-with')
    end

    # Topic Index
    topic_file = "_data/#{theme['topic-index-data'] || 'topic-index'}.csv"
    topics = csv(topic_file) || []
    if theme['topic-index'] == false
      line(:off, 'Topic Index', 'turned off (topic-index: false in theme.yml)')
    elsif topics.empty?
      line(:none, 'Topic Index', 'not used (an optional extra; search already finds any name)')
      hint "To add one: #{topic_file}, by hand or with the ohd-topic-index skill / Transcript Prep step 5"
    else
      terms = topics.sum { |r| r['terms'].to_s.split(';').count { |t| !t.strip.empty? } }
      with_terms = transcripts.count { |_, rows| (rows || []).first&.key?('terms') }
      notes = topics.sum { |r| r['terms'].to_s.split(';').count { |t| t.include?(':') } }
      detail = "#{plural(topics.size, 'heading')}, #{plural(terms, 'subject')} (#{notes} with reader-facing notes)"
      detail += "; #{with_terms} of #{count} transcripts carry a terms column" if with_terms.positive?
      line(:on, 'Topic Index', detail)
      made_with(theme, 'topic-index-made-with')
    end

    puts
    record = File.exist?('_processing/log.csv')
    puts record ? 'Processing record: _processing/log.csv (not published)' : 'Processing record: none (_processing/ is written by Transcript Prep and the skills)'
    puts
  end

  def made_with(theme, key)
    text = theme[key].to_s.strip
    hint(text.empty? ? "no \"How this was made\" note (#{key} in theme.yml)" : "note: #{text}")
  end
end

namespace :ohd do
  desc 'Show which Oral History as Data features are on and how to turn on the rest'
  task :status do
    OhdStatus.run
  end
end
