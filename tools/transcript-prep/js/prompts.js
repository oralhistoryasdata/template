/*
 * The instructions and answer formats sent to the AI model. Shared by the browser tool
 * (js/app.js) and described for the Claude Code skill (.claude/skills/ohd-transcripts).
 *
 * The model only ever reads numbered lines and answers with line numbers. It never
 * rewrites transcript text; code applies its answers to the CSV files.
 */
(function (root) {
  'use strict';

  var SHARED = [
    'You are helping an oral history project index its interviews so that readers of a public web exhibit can find passages by topic.',
    'Each interview is given as numbered lines: [line number] SPEAKER: text. A line is one paragraph or one turn of speech.',
    'Answer only with the JSON object described. Refer to passages by line number. Never quote, correct or rewrite the transcript.'
  ].join('\n');

  var FORMAT = {
    system: 'You look at the opening of a transcript file and describe how it is laid out, so that a program can split it into speaker turns. Answer only with the JSON object described.',
    user: function (sample) {
      return [
        'Below are lines from a transcript file, as extracted from a document (there may be scanning errors).',
        'Decide how turns are marked:',
        '- "speakers": turns begin with a speaker label followed by a colon, such as "JS:", "Q:", "Interviewer:" or "Mary Smith:".',
        '- "stamps": each block begins with a line holding a time (and perhaps a speaker name), with the words on the lines after it.',
        '- "plain": neither; just paragraphs.',
        'List every speaker label exactly as it is written in the file, without the colon (for example "JS", "Q"). Include labels a scanner may have garbled only if they clearly recur.',
        'If you can tell who each label is from the text, give their full names.',
        '',
        '<transcript_sample>',
        sample,
        '</transcript_sample>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: ['speakers', 'stamps', 'plain'] },
        speakers: {
          type: 'array',
          items: {
            type: 'object',
            properties: { label: { type: 'string' }, name: { type: 'string' } },
            required: ['label', 'name'],
            additionalProperties: false
          }
        },
        note: { type: 'string' }
      },
      required: ['mode', 'speakers', 'note'],
      additionalProperties: false
    }
  };

  // sections for the interview's Index tab (_data/indexes/<objectid>.csv)
  var SECTIONS = [
    'divide the interview into sections for an index that a reader can scan before listening. Start a new section wherever the conversation moves to a new subject, usually every few minutes of talk (very roughly every 15 to 40 lines). For each section give:',
    '- start: the number of the line where it begins.',
    '- title: the subjects covered, as short phrases separated by semicolons (for example "Family homestead; riding stride saddle").',
    '- description: two or three plain sentences in the third person summarising what is said, naming the people and places that come up. Summarise; do not quote.'
  ].join('\n');

  var SECTION_SCHEMA = {
    type: 'array',
    items: {
      type: 'object',
      properties: { start: { type: 'integer' }, title: { type: 'string' }, description: { type: 'string' } },
      required: ['start', 'title', 'description'],
      additionalProperties: false
    }
  };

  var DISCOVER = {
    system: SHARED,
    // sections: also ask for the index sections in the same reading
    user: function (interview, part, sections) {
      return [
        'Read this ' + (part ? 'part of an ' : '') + 'interview and list the topics it covers, as a researcher would when first coding it.',
        '',
        'For each topic give:',
        '- name: two to four plain words a general reader would recognise (for example "farm work", "schooling", "courtship and marriage").',
        '- description: one sentence on what is said about it here.',
        '- ranges: the passages where it is discussed, as [first line, last line] pairs.',
        '',
        'Aim for 6 to 14 topics. Prefer topics that another interview in the same collection might share over ones unique to a single anecdote. Leave out greetings, recording set-up and small talk.',
        'Also give a one- or two-sentence summary of the interview, and the names of the interviewee and interviewer if the text makes them clear (otherwise an empty string).',
        sections ? '\nSeparately, ' + SECTIONS : '',
        '',
        '<interview id="' + interview.id + '">',
        part || interview.numbered,
        '</interview>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        summary: { type: 'string' },
        interviewee: { type: 'string' },
        interviewer: { type: 'string' },
        topics: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              name: { type: 'string' },
              description: { type: 'string' },
              ranges: { type: 'array', items: { type: 'array', items: { type: 'integer' } } }
            },
            required: ['name', 'description', 'ranges'],
            additionalProperties: false
          }
        }
      },
      required: ['summary', 'interviewee', 'interviewer', 'topics'],
      additionalProperties: false
    }
  };

  DISCOVER.schemaWithSections = JSON.parse(JSON.stringify(DISCOVER.schema));
  DISCOVER.schemaWithSections.properties.sections = SECTION_SCHEMA;
  DISCOVER.schemaWithSections.required.push('sections');

  // the index alone, for interviews whose topics have already been found
  var INDEX = {
    system: SHARED,
    user: function (interview, part) {
      return [
        'Read this ' + (part ? 'part of an ' : '') + 'interview and ' + SECTIONS,
        '',
        '<interview id="' + interview.id + '">',
        part || interview.numbered,
        '</interview>'
      ].join('\n');
    },
    schema: { type: 'object', properties: { sections: SECTION_SCHEMA }, required: ['sections'], additionalProperties: false }
  };

  var CONSOLIDATE = {
    system: SHARED,
    user: function (candidates, target, keep) {
      return [
        'Below are the topics found separately in each interview of one collection, with how many lines each covers.',
        'Combine them into a single list of about ' + target + ' topics (never more than 20) for the whole collection. Readers will use this list to browse every interview, and each topic gets its own color in a chart.',
        '',
        'A good list:',
        '- covers what most of the collection is about; merge near-duplicates and fold small topics into broader ones;',
        '- has topics that are distinct from one another, each broad enough to occur in several interviews where the collection allows;',
        '- uses plain words, not jargon or abbreviations.',
        '',
        'For each topic give:',
        '- tag: a short label of one or two lowercase words, shown on buttons (for example "farming", "school days"). Letters, digits and spaces only.',
        '- description: a phrase of up to eight words that completes "passages about ..." (for example "work on the farm and ranch").',
        '- guidance: one or two sentences telling a coder what belongs under this topic and what does not.',
        '- merged: the names of the candidate topics you folded into it.',
        keep && keep.length ? '\nKeep these existing topics, with their tags unchanged, and add others around them:\n' + keep.map(function (t) { return '- ' + t.tag + ': ' + t.description; }).join('\n') : '',
        '',
        '<candidate_topics>',
        candidates,
        '</candidate_topics>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        topics: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              tag: { type: 'string' },
              description: { type: 'string' },
              guidance: { type: 'string' },
              merged: { type: 'array', items: { type: 'string' } }
            },
            required: ['tag', 'description', 'guidance', 'merged'],
            additionalProperties: false
          }
        }
      },
      required: ['topics'],
      additionalProperties: false
    }
  };

  var TAG = {
    system: SHARED,
    user: function (interview, part, topics) {
      return [
        'Mark where each topic below is discussed in this ' + (part ? 'part of an ' : '') + 'interview.',
        '',
        '<topics>',
        topics.map(function (t) { return '- ' + t.tag + ': ' + t.description + (t.guidance ? ' (' + t.guidance + ')' : ''); }).join('\n'),
        '</topics>',
        '',
        'Rules:',
        '- Use only the tags listed, spelled exactly as given.',
        '- Give each passage as a range of consecutive lines. Include the question that opens a passage and the short replies inside it, so a reader who jumps there has the context.',
        '- A line may carry more than one topic; give a separate range for each.',
        '- Tag a passage only when the topic is really being discussed, not merely mentioned in passing. Leave greetings, set-up and small talk untagged. It is normal for a good share of the lines to carry no tag.',
        '- Every line number must be one that appears below.',
        '',
        '<interview id="' + interview.id + '">',
        part || interview.numbered,
        '</interview>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        ranges: {
          type: 'array',
          items: {
            type: 'object',
            properties: { start: { type: 'integer' }, end: { type: 'integer' }, tag: { type: 'string' } },
            required: ['start', 'end', 'tag'],
            additionalProperties: false
          }
        }
      },
      required: ['ranges'],
      additionalProperties: false
    }
  };

  /* ---------- the subject index ---------- */

  var KINDS = ['person', 'place', 'organization', 'event', 'thing', 'practice', 'work', 'idea'];

  var MENTIONS = {
    system: SHARED,
    user: function (interview, part) {
      return [
        'List the specific things that this ' + (part ? 'part of an ' : '') + 'interview names or plainly talks about, for a subject index of the whole collection: the kind of index found at the back of a book, where a reader looks up a person, a place or a thing and finds every passage on it.',
        '',
        'Include people (other than the two speakers themselves), places, organizations and businesses, events and periods, objects, tools and technologies, practices and activities, works (books, songs, films, software), and conditions or ideas that are discussed (for example "alcoholism", "homesteading", "revision").',
        'Leave out words too general to look up ("house", "work", "time") and things that are only named in a list with nothing said about them.',
        '',
        'For each give:',
        '- name: the form a reader would look up. The fullest name the text supports ("Axel Anderson", not "Axel"); singular; lower case unless it is a proper name.',
        '- kind: one of ' + KINDS.join(', ') + '.',
        '- lines: the numbers of the lines where it is mentioned or discussed. Include a line that is plainly about it even when the word itself is not used there.',
        '',
        'Give the same thing one name throughout, whatever the speakers call it from line to line. Aim for the things most worth finding, usually 15 to 50 here.',
        '',
        '<interview id="' + interview.id + '">',
        part || interview.numbered,
        '</interview>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        mentions: {
          type: 'array',
          items: {
            type: 'object',
            properties: { name: { type: 'string' }, kind: { type: 'string', enum: KINDS }, lines: { type: 'array', items: { type: 'integer' } } },
            required: ['name', 'kind', 'lines'],
            additionalProperties: false
          }
        }
      },
      required: ['mentions'],
      additionalProperties: false
    }
  };

  var THESAURUS = {
    system: 'You are helping an oral history project build the subject index for a public web exhibit of its interviews. Answer only with the JSON object described.',
    // names: "- name [kind], N lines in M interviews" lines; known: categories already made from earlier names
    user: function (names, known) {
      return [
        'Below are names of things found across the interviews of one collection, with how often each comes up. Organise them into a subject index.',
        '',
        '1. Fold together names for the same thing: spelling variants, nicknames, short and full forms. Choose the best one as the label and list the others under "includes".',
        '2. Fold narrower things into a broader heading where a reader would look for them together, and list them under "includes": for example "Alcohol" with whiskey, moonshine, drinking, saloons; "Addiction" with alcoholism and drug use. You may write a heading of your own for this. Keep a thing as its own term when it comes up often enough to be looked up on its own.',
        '3. Sort the terms into categories a reader can browse, such as People, Places, Organizations, Events, Work, Tools and technology, Home and family. Use between 4 and 12 categories and name them for this collection.',
        '',
        'Write every name under "includes" exactly as it is given below, so that it can be found in the transcripts. Leave out names that are too general to be useful.',
        'Give a definition (one short sentence) only where a reader today would need one, such as an unfamiliar term, a local nickname or an abbreviation; otherwise an empty string.',
        known && known.length ? '\nThese categories already exist from names sorted earlier. Use them where they fit, and add others if needed: ' + known.join('; ') + '.' : '',
        '',
        '<names>',
        names,
        '</names>'
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        categories: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              category: { type: 'string' },
              terms: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: { label: { type: 'string' }, includes: { type: 'array', items: { type: 'string' } }, definition: { type: 'string' } },
                  required: ['label', 'includes', 'definition'],
                  additionalProperties: false
                }
              }
            },
            required: ['category', 'terms'],
            additionalProperties: false
          }
        }
      },
      required: ['categories'],
      additionalProperties: false
    }
  };

  root.OHDPrompts = { format: FORMAT, discover: DISCOVER, index: INDEX, consolidate: CONSOLIDATE, tag: TAG, mentions: MENTIONS, thesaurus: THESAURUS, kinds: KINDS };
})(typeof window !== 'undefined' ? window : globalThis);
