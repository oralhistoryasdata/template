# frozen_string_literal: true

# Feature switches: a feature is on when its data is there
#
# Themes, the Topic Index and Search are optional layers. Nothing has to be "turned on":
# each one appears once the file it reads exists, and _data/theme.yml can turn it off.
#
#   feature        on when                                                     off with (theme.yml)
#   themes         _data/filters.csv has rows (or themes-tags: all)            themes-page: false
#   topic-index    _data/topic-index.csv has rows                              topic-index: false
#   search         always (the index is built by `rake search_index`/Actions)  passage-search: false
#
# After the data is read this plugin:
#   1. sets site.data.ohd_features ({ 'themes' => true, 'topic-index' => false, ... }) for templates;
#   2. drops rows from _data/config-nav.csv whose optional `requires` column names a feature that
#      is off, and any dropdown parent left with no children. Every nav, footer and home-page
#      link that reads config-nav then leaves the page out without further checks.
#
# `rake ohd:status` (rakelib/ohd_status.rake) reports the same switches from the command line.

module OhdFeatureSwitches
  def self.rows?(data)
    data.is_a?(Array) && !data.empty?
  end

  def self.features(site)
    theme = site.data['theme'].is_a?(Hash) ? site.data['theme'] : {}
    all_tags = theme['themes-tags'].to_s.strip.downcase == 'all'
    topic_data = theme['topic-index-data'] || 'topic-index'

    {
      'themes' => theme['themes-page'] != false && (rows?(site.data['filters']) || all_tags),
      'topic-index' => theme['topic-index'] != false && rows?(site.data[topic_data]),
      'search' => theme['passage-search'] != false
    }
  end

  def self.prune_nav(nav, features)
    return nav unless nav.is_a?(Array)

    kept = nav.reject do |row|
      need = row['requires'].to_s.strip
      !need.empty? && features[need] == false
    end
    # a dropdown parent (no stub) with nothing left under it goes too
    kept.reject do |row|
      row['stub'].to_s.strip.empty? &&
        kept.none? { |child| child['dropdown_parent'] == row['display_name'] }
    end
  end

  def self.apply(site)
    features = features(site)
    site.data['ohd_features'] = features
    before = site.data['config-nav']
    after = prune_nav(before, features)
    if before.is_a?(Array) && after.size < before.size
      off = features.reject { |_, on| on }.keys
      Jekyll.logger.info 'Features:', "off: #{off.join(', ')} (no data yet, or turned off in theme.yml); left out of the nav"
    end
    site.data['config-nav'] = after
  end
end

# :low so it runs after legacy_theme_keys.rb has copied old theme.yml option names to new ones
Jekyll::Hooks.register :site, :post_read, priority: :low do |site|
  OhdFeatureSwitches.apply(site)
end
