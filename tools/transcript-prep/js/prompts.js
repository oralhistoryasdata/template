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

  // sections for the interview's transcript index (the Index tab) (_data/indexes/<objectid>.csv)
  var SECTIONS = [
    'divide the interview into sections for an index that a reader can scan before reading or listening. Let the conversation set the sections: a new section begins where the talk genuinely turns to a new subject, usually with a question from the interviewer that opens one, or where the speaker moves on to a different period, place, person or kind of experience.',
    'Sections will be uneven, and that is right. One long story or extended discussion is a single section however many lines it runs; a short exchange can be a section of its own if it is a distinct subject. Do not cut an anecdote or an answer in half, do not start a section for a passing aside or a follow-up question on the same subject, and do not aim for any particular section length. The index must stay skimmable at a glance, so favor fewer, broader sections over many narrow ones. When a conversation keeps going back and forth between a few subjects, do not start a new section at every switch: keep the whole stretch as one section and list the subjects in its title. As a sanity check, most interviews end up with somewhere around ten to thirty sections; a count far beyond that means the sections are too fine, so merge neighbors. Many transcripts have few timestamps or none, so judge only from what is said. For each section give:',
    '- start: the number of the line where it begins: the line that opens the subject (usually the question that introduces it), not the middle of an answer.',
    '- title: the subjects covered, as short phrases separated by semicolons (for example "Family homestead; riding stride saddle").',
    '- description: two to four plain sentences in the third person summarising what is said, naming the people and places that come up. In a long section, say how the discussion moves through it, so a reader can tell what is in it without opening the transcript. Summarise; do not quote.'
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

  /* ---------- splitting long paragraphs ---------- */

  var SPLIT = {
    system: [
      'You are helping an oral history project break very long paragraphs of an interview transcript into shorter ones, so that readers and search can land on the part they want.',
      'Each paragraph is given as numbered sentences: [sentence number] (word count) text. Answer only with the JSON object described, referring to sentences by number. Never quote, correct or rewrite the transcript.'
    ].join('\n'),
    user: function (cells, target, min) {
      return [
        'For each paragraph below, choose where new paragraphs should begin.',
        '',
        'Rules:',
        '- Give the numbers of the sentences that should START a new paragraph. Never give 0: the first sentence always starts the first paragraph.',
        '- Break where the speaker turns to a new subject, a new story or episode, a new person or place, a different time, or from telling to reflecting. Do not break in the middle of a thought, an anecdote or a list, or between a sentence and its direct follow-up ("And that was why.").',
        '- Aim for paragraphs of about ' + target + ' words and never under ' + min + ' words. Use the word counts. A paragraph that is long but one single story may be broken at its quietest point; every paragraph here is too long and needs at least one break.',
        '- Every number must be a sentence number that appears in that paragraph.',
        '',
        cells.map(function (cell) {
          return '<paragraph line="' + cell.line + '">\n' + cell.sentences.map(function (s, n) { return '[' + n + '] (' + s.words + ') ' + s.text; }).join('\n') + '\n</paragraph>';
        }).join('\n\n')
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        paragraphs: {
          type: 'array',
          items: {
            type: 'object',
            properties: { line: { type: 'integer' }, starts: { type: 'array', items: { type: 'integer' } } },
            required: ['line', 'starts'],
            additionalProperties: false
          }
        }
      },
      required: ['paragraphs'],
      additionalProperties: false
    }
  };

  /* ---------- the topic index ---------- */

  // What the index is for. Every request in this step carries it.
  var PURPOSE = [
    'You are helping an oral history project build a topic index for a public web exhibit of its interviews.',
    'The index is not an inventory of everything mentioned. It is a portrait of the particular time, place and way of life these narrators describe: the things a reader could learn about here and not in any other collection.',
    'Answer only with the JSON object described.'
  ].join('\n');

  var KINDS = ['place', 'person', 'organization', 'event', 'thing', 'practice', 'work'];

  function portraitBlock(portrait) {
    return portrait ? ['<collection_portrait>', portrait, '</collection_portrait>', ''] : [];
  }

  // a paragraph on what this collection is, written from the summaries made in step 2
  var PORTRAIT = {
    system: PURPOSE,
    user: function (summaries, topics) {
      return [
        'Below are summaries of the interviews in one collection' + (topics ? ', and the topics found across them' : '') + '.',
        'Write a portrait of the collection in 90 to 150 words, as plain sentences: where and when these lives were lived, who the narrators are, the kinds of work, institutions and events that shaped them, and what sets this collection apart from other oral histories.',
        'Use only what the summaries say. Name places, industries, organizations and events where they are given. Do not praise the collection or address the reader.',
        '',
        '<interviews>',
        summaries,
        '</interviews>',
        topics ? '\n<topics>\n' + topics + '\n</topics>' : ''
      ].join('\n');
    },
    schema: {
      type: 'object',
      properties: { portrait: { type: 'string' } },
      required: ['portrait'],
      additionalProperties: false
    }
  };

  // one reading of an interview: the few things in it that belong in the index
  var NOMINATE = {
    system: PURPOSE + '\nEach interview is given as numbered lines: [line number] SPEAKER: text. Refer to passages by line number. Never rewrite the transcript.',
    user: function (interview, part, portrait, limit) {
      return portraitBlock(portrait).concat([
        'Read this ' + (part ? 'part of an ' : '') + 'interview and nominate what belongs in the topic index.',
        '',
        'PLACES. List every named place that something is said about: towns, rivers, camps, streets, buildings, farms, districts. Places do not count toward the limit below.',
        '',
        'EVERYTHING ELSE. Choose at most ' + limit + ' things, the ones that belong most to this time, place and way of life:',
        '- organizations, businesses, schools, churches, lodges and clubs, by name;',
        '- events with a name or a date: a fire, a flood, a strike, a closure, a celebration;',
        '- objects, tools, foods, machines and ways of doing things that a reader today would have to have explained, or that were done differently here;',
        '- local words and expressions for things;',
        '- people outside the speaker\'s own family who mattered locally (a doctor, a teacher, a mill owner) and public figures.',
        'Ask of each: would it appear in the index of any oral history collection? If so, leave it out.',
        '',
        'Always leave out:',
        '- family relationships and the speaker\'s own relatives (mother, uncle, a husband by name);',
        '- everyday things with nothing particular said about them (house, car, dinner, school, church, work);',
        '- themes and abstractions the speakers do not name themselves (gender roles, work-life balance, economic hardship). Broad themes are handled elsewhere.',
        '',
        'For each give:',
        '- name: in words that are used in the interview, so that it can be found there. The fullest form the text supports; singular; lower case unless it is a proper name. No notes or brackets.',
        '- kind: one of ' + KINDS.join(', ') + '.',
        '- says: one plain sentence, at most 25 words, on what the speaker says about it. From this interview only; nothing from your own knowledge.',
        '- lines: the numbers of the lines where it is talked about.',
        '',
        '<interview id="' + interview.id + '">',
        part || interview.numbered,
        '</interview>'
      ]).join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        subjects: {
          type: 'array',
          items: {
            type: 'object',
            properties: { name: { type: 'string' }, kind: { type: 'string', enum: KINDS }, says: { type: 'string' }, lines: { type: 'array', items: { type: 'integer' } } },
            required: ['name', 'kind', 'says', 'lines'],
            additionalProperties: false
          }
        }
      },
      required: ['subjects'],
      additionalProperties: false
    }
  };

  // the headings of the index, decided once with every nomination in view
  var FRAME = {
    system: PURPOSE,
    user: function (portrait, names) {
      return portraitBlock(portrait).concat([
        'Below is everything nominated for the topic index of this collection, with the number of interviews each came from.',
        'Propose between 5 and 9 categories for a reader to browse. Name them for this collection, not for collections in general: "The mills and the woods" rather than "Work"; "Fires, floods and the mines" rather than "Events". A category should hold at least five of the things listed; use fewer categories when the list is short.',
        'Places have their own category, called "Places", which is made already: do not propose one for them.',
        'For each category give its name (at most five words) and one sentence on what belongs in it.',
        '',
        '<nominated>',
        names,
        '</nominated>'
      ]).join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        categories: {
          type: 'array',
          items: {
            type: 'object',
            properties: { name: { type: 'string' }, about: { type: 'string' } },
            required: ['name', 'about'],
            additionalProperties: false
          }
        }
      },
      required: ['categories'],
      additionalProperties: false
    }
  };

  var REASONS = ['everyday', 'not particular to this collection', 'private person', 'too vague'];

  // file a lot of nominations under the headings; things are referred to by number, never retyped
  var SORT = {
    system: PURPOSE,
    // categories: "1. Name: what belongs"; items: "12. name [kind], 3 interviews. Speakers say: ..."; existing: "category number: label; label"
    // notes: true to ask for a one-sentence note on each entry (shown to readers); otherwise the note is left empty
    user: function (portrait, categories, items, existing, notes) {
      return portraitBlock(portrait).concat([
        'Below are numbered things nominated for the topic index, and the categories of the index. Make index entries from them.',
        '',
        'An entry is one thing a reader would look up. For each entry give:',
        '- category: the number of the category it belongs in.',
        '- label: the heading a reader would look for. Usually the name of one of the things, written as it is given.',
        '- items: the numbers of the things it covers. Put together different names for the same thing (spellings, short and full forms, nicknames). Put a narrower thing under a broader entry only when a reader would look for them together and the narrower one is not worth an entry of its own.',
        notes
          ? '- note: one sentence, at most 25 words, on what the speakers say about it, drawn from the lines after "Speakers say". Not a dictionary definition, and nothing from your own knowledge. An empty string if they say nothing particular.'
          : '- note: always an empty string.',
        '',
        'Every number belongs either in exactly one entry or in "left_out". Leave a thing out, with a reason, when it is:',
        '- "everyday": found in any household or any life, with nothing particular said about it here;',
        '- "not particular to this collection": it would appear in the index of any oral history collection;',
        '- "private person": a person named in a single interview who is not a public or local figure;',
        '- "too vague": a reader could not tell what it refers to.',
        'Things marked [place] always go in the Places category, and are left out only when they are too vague. Give a town one entry; put a place inside it (a street, a building) under the town only if little is said about it.',
        'When in doubt about anything else, leave it out: a short index of the particular is the aim.',
        existing ? '\nThese entries were made from things sorted earlier. To add to one, use its label exactly:\n' + existing : '',
        '',
        '<categories>',
        categories,
        '</categories>',
        '',
        '<things>',
        items,
        '</things>'
      ]).join('\n');
    },
    schema: {
      type: 'object',
      properties: {
        entries: {
          type: 'array',
          items: {
            type: 'object',
            properties: { category: { type: 'integer' }, label: { type: 'string' }, items: { type: 'array', items: { type: 'integer' } }, note: { type: 'string' } },
            required: ['category', 'label', 'items', 'note'],
            additionalProperties: false
          }
        },
        left_out: {
          type: 'array',
          items: {
            type: 'object',
            properties: { item: { type: 'integer' }, reason: { type: 'string', enum: REASONS } },
            required: ['item', 'reason'],
            additionalProperties: false
          }
        }
      },
      required: ['entries', 'left_out'],
      additionalProperties: false
    }
  };

  root.OHDPrompts = { format: FORMAT, discover: DISCOVER, index: INDEX, consolidate: CONSOLIDATE, tag: TAG, split: SPLIT, portrait: PORTRAIT, nominate: NOMINATE, frame: FRAME, sort: SORT, kinds: KINDS, reasons: REASONS };
})(typeof window !== 'undefined' ? window : globalThis);
