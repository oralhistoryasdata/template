# frozen_string_literal: true

# Old _data/theme.yml keys -> current keys
#
# The Subject Index became the Topic Index and the visualization became Themes. A site that
# still has the old option names in _data/theme.yml keeps working: after the data is read,
# any old key that is set (and whose new key is not) is copied to the new name, so both the
# plugins and the Liquid templates only ever look for the new names.
#
#   old key                                  new key
#   subject-index                            topic-index
#   subject-drawer                           topic-drawer
#   subject-map-<option>                     topic-index-<option>
#   visualization-size                       themes-size
#   visualization-compact-threshold          themes-compact-threshold
#   topic-viz-row-label | topic-viz-label    themes-label
#   topic-viz-<option>                       themes-<option>
#   home-page-visualization                  home-page-themes
#
# The data file _data/subject-map.csv is now _data/topic-index.csv (or point topic-index-data at
# the old name), and the page and layout files are named for the new features; see docs/transcripts.md.

module OhdLegacyThemeKeys
  EXACT = {
    'subject-index' => 'topic-index',
    'subject-drawer' => 'topic-drawer',
    'visualization-size' => 'themes-size',
    'visualization-compact-threshold' => 'themes-compact-threshold',
    'topic-viz-row-label' => 'themes-label',
    'home-page-visualization' => 'home-page-themes'
  }.freeze

  PREFIXES = {
    'subject-map-' => 'topic-index-',
    'topic-viz-' => 'themes-'
  }.freeze

  def self.new_key(old)
    return EXACT[old] if EXACT.key?(old)

    PREFIXES.each do |from, to|
      return old.sub(from, to) if old.start_with?(from)
    end
    nil
  end

  def self.apply(theme)
    return theme unless theme.is_a?(Hash)

    theme.keys.each do |old|
      new = new_key(old.to_s)
      next if new.nil? || theme.key?(new) || theme[old].nil?

      theme[new] = theme[old]
      Jekyll.logger.warn 'theme.yml:', "'#{old}' is now '#{new}'; the old name still works for now."
    end
    theme
  end
end

Jekyll::Hooks.register :site, :post_read do |site|
  OhdLegacyThemeKeys.apply(site.data['theme'])
end
