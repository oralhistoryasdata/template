# frozen_string_literal: true

# Keep the passage search index in step while previewing
#
# The search index (_site/pagefind) is built apart from the site, by utilities/build_search_index.rb
# (`rake search_index`). During `jekyll serve` / `rake serve` this runs that script after every
# rebuild, so turning the Topic Index on or off, editing transcripts, tags or topic-index.csv shows
# up on the Search page without a separate step. The script skips itself when nothing it reads has
# changed (about a second); a real rebuild of the index takes 10-20 seconds.
#
# Only while serving: `jekyll build`, `rake deploy` and the GitHub Actions workflow build the index
# themselves. Off with `passage-search: false` in _data/theme.yml.

module OhdSearchIndexOnServe
  SCRIPT = 'utilities/build_search_index.rb'

  def self.run(site)
    return unless site.config['serving']

    theme = site.data['theme'].is_a?(Hash) ? site.data['theme'] : {}
    return if theme['passage-search'] == false

    script = File.join(site.source, SCRIPT)
    return unless File.exist?(script)

    Dir.chdir(site.source) do
      ok = system(RbConfig.ruby, SCRIPT, "--site=#{site.dest}", "--out=#{File.join(site.dest, 'pagefind')}")
      Jekyll.logger.warn 'Search:', 'the search index did not build; run `rake search_index` to see why' unless ok
    end
  end
end

# :high so the index is written before livereload tells the browser to reload
Jekyll::Hooks.register :site, :post_write, priority: :high do |site|
  OhdSearchIndexOnServe.run(site)
end
