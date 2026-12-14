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

  root.OHDPrompts = { format: FORMAT, discover: DISCOVER, index: INDEX, consolidate: CONSOLIDATE, tag: TAG, split: SPLIT };
})(typeof window !== 'undefined' ? window : globalThis);
