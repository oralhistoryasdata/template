###############################################################################
# TASK: deploy
#
# shortcut to deploy jekyll site using the production environment.
# Builds the site, then the passage search index (which reads the built topic index).
###############################################################################

desc 'Build site with production env, then the search index'
task :deploy do
  ENV['JEKYLL_ENV'] = 'production'
  system('bundle', 'exec', 'jekyll', 'build') && Rake::Task[:search_index].invoke
end

###############################################################################
# TASK: search_index
#
# Build the passage search index (Pagefind) straight into _site/pagefind. Ruby only:
# utilities/build_search_index.rb stages one small HTML file per passage and runs the
# pagefind binary that ships in the jekyll-pagefind gem (see the Gemfile). Jekyll never
# copies or deletes that folder (keep_files in _config.yml), so this is a separate step
# from the site build: run it only when transcript text, tags, terms or the topic
# index change. It skips itself when nothing it reads has changed.
#
#   rake search_index            # build if anything changed
#   rake search_index FORCE=1    # rebuild regardless
#
# It reads the topic index from a built _site (for the "Topic Index" filter),
# so a site build is run first if _site is missing.
###############################################################################

desc 'Build the passage search index (Pagefind) into _site/pagefind'
task :search_index do
  system('bundle', 'exec', 'jekyll', 'build') unless File.exist?('_site/topic-index.html')
  cmd = ['ruby', 'utilities/build_search_index.rb']
  cmd << '--force' if ENV['FORCE']
  system(*cmd) || abort('search index failed')
end

###############################################################################
# TASK: serve
#
# Work on layouts, styles and scripts without rebuilding the search index: it lives
# in _site/pagefind, which Jekyll leaves alone, so edits show up on refresh.
###############################################################################

desc 'Serve the site; builds the site and search index first only if they are missing'
task :serve do
  Rake::Task[:search_index].invoke unless File.exist?('_site/pagefind/pagefind.js')
  system('bundle', 'exec', 'jekyll', 'serve', '--livereload', '--skip-initial-build')
end
