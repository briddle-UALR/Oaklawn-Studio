"""Frontend redesign Step 6: Verify charts tabs, Historical summaries first, no inline styles, accessibility.

The tabs are GET links (`?tab=`) that only choose which existing sections are shown: no tab, or an unknown one, shows
the whole page exactly as before, and every form keeps its action, method and inputs. Historical shows its action and
summaries before the detailed tables, which are collapsed but still contain every row. Synthetic data only."""
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import test_web_verification as tv
from test_racing_verification_v1 import chart_csv

TEMPLATES = ROOT / 'web' / 'templates'
SECTIONS = {'upload': ['upload'], 'review': ['review', 'archive'], 'coverage': ['coverage'], 'history': ['audit']}
ALL_IDS = [i for ids in SECTIONS.values() for i in ids]
FORM_RE = re.compile(r'<form[^>]*>')


def tab_nav(body):
    return re.search(r'<nav class="section-tabs"[^>]*>(.*?)</nav>', body, re.S).group(1)


def forms(body):
    """(action, method, sorted input names) for every form on a page."""
    out = []
    for m in re.finditer(r'(<form[^>]*>)(.*?)</form>', body, re.S):
        action = re.search(r'action="([^"]*)"', m.group(1))
        method = re.search(r'method="([^"]*)"', m.group(1))
        names = sorted(set(re.findall(r'name="([^"]+)"', m.group(2))))
        out.append((action and action.group(1), (method.group(1) if method else 'GET').upper(), names))
    return out


class VerifyChartsTabTests(unittest.TestCase):
    setUp = tv.VerificationPageTests.setUp
    tearDown = tv.VerificationPageTests.tearDown
    csrf = tv.VerificationPageTests.csrf
    upload = tv.VerificationPageTests.upload
    review = tv.VerificationPageTests.review
    status = tv.VerificationPageTests.status

    def get(self, url):
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200, url)
        return r.get_data(as_text=True)

    def test_no_tab_shows_every_section_as_before(self):
        body = self.get('/verification')
        for section in ALL_IDS:
            self.assertIn(f'id="{section}"', body)
        self.assertIn('aria-label="Verification steps"', body)          # the old jump bar, with its #anchors
        for anchor in ('#upload', '#review', '#coverage', '#archive', '#audit'):
            self.assertIn(f'href="{anchor}"', body)
        nav = tab_nav(body)
        self.assertEqual(nav.count('aria-current="page"'), 1)
        self.assertRegex(nav, r'aria-current="page">All sections</a>')

    def test_each_tab_shows_only_its_sections(self):
        for tab, ids in SECTIONS.items():
            body = self.get(f'/verification?tab={tab}')
            for section in ALL_IDS:
                (self.assertIn if section in ids else self.assertNotIn)(f'id="{section}"', body, (tab, section))
            self.assertNotIn('aria-label="Verification steps"', body)
            nav = tab_nav(body)
            self.assertEqual(nav.count('aria-current="page"'), 1, tab)
            self.assertRegex(nav, rf'href="/verification\?tab={tab}" aria-current="page">{studio.VERIFICATION_TABS[tab]}')
            self.assertIn('Chart <em>verification</em>', body)          # heading and metrics stay on every tab
            self.assertIn('APPROVED FOR TRAINING', body)

    def test_tab_labels_and_plain_links(self):
        self.assertEqual(list(studio.VERIFICATION_TABS.values()), ['Upload charts', 'Review queue', 'Coverage', 'History'])
        nav = tab_nav(self.get('/verification'))
        self.assertEqual(re.findall(r'href="([^"]+)"', nav),
                         ['/verification', '/verification?tab=upload', '/verification?tab=review',
                          '/verification?tab=coverage', '/verification?tab=history'])
        self.assertNotIn('<script', nav)
        self.assertNotIn('onclick', nav)

    def test_unknown_or_empty_tab_falls_back_to_the_whole_page(self):
        whole = self.get('/verification')
        for url in ('/verification?tab=', '/verification?tab=bogus', '/verification?tab=UPLOAD',
                    '/verification?tab=upload%20', '/verification?tab=<script>'):
            self.assertEqual(self.get(url), whole, url)

    def test_forms_are_unchanged_and_split_across_the_tabs(self):
        self.upload(chart_csv())                    # a matched race: the bulk form and a per-race review form appear
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        whole = forms(self.get('/verification'))
        self.assertEqual({f[0] for f in whole},
                         {'/verification/batch', '/verification/bulk-approve', '/verification/review'})
        self.assertNotIn('back_tab', repr(whole))                  # batch C: the whole page is unchanged
        split = []
        for tab in SECTIONS:
            body = self.get(f'/verification?tab={tab}')
            for action, method, names in forms(body):
                # Batch C: a form on a tab also carries a hidden back_tab (its redirect returns to the tab); nothing else.
                self.assertIn('back_tab', names, (tab, action))
                split.append((action, method, [n for n in names if n != 'back_tab']))
            self.assertEqual(body.count(f'<input type="hidden" name="back_tab" value="{tab}">'), len(forms(body)), tab)
        self.assertEqual(sorted(split), sorted(whole))             # every form exactly once, same inputs
        self.assertEqual({f[0] for f in forms(self.get('/verification?tab=upload'))}, {'/verification/batch'})
        self.assertEqual({f[0] for f in forms(self.get('/verification?tab=review'))},
                         {'/verification/bulk-approve', '/verification/review'})

    def test_review_from_the_review_tab_still_records(self):
        self.upload(chart_csv())
        body = self.get('/verification?tab=review')
        self.assertIn('1 waiting', tab_nav(body))
        r = self.review('approve', confirm='yes', note='checked on the review tab')
        self.assertIn(b'approve recorded by Reviewer', r.data)
        self.assertEqual(self.status(), 'APPROVED')
        self.assertIn('checked on the review tab', self.get('/verification?tab=history'))

    def test_status_filter_stays_on_the_review_tab(self):
        body = self.get('/verification?tab=review&status=UNVERIFIED')
        self.assertIn('href="/verification?status=UNVERIFIED&amp;tab=review"', body)
        self.assertIn('href="/verification?tab=review"', body)
        self.assertIn(tv.KEY, body)
        self.assertIn('No races with this status.', self.get('/verification?tab=review&status=APPROVED'))


class InlineStyleAndAccessibilityTests(unittest.TestCase):
    def setUp(self):
        studio.app.config['TESTING'] = True
        self.client = studio.app.test_client()

    def test_no_inline_styles_in_any_template(self):
        for path in sorted(TEMPLATES.glob('*.html')):
            text = path.read_text(encoding='utf-8')
            self.assertNotRegex(text, r'\sstyle\s*=', path.name)
            self.assertNotIn('<style', text, path.name)


    def test_skip_link_and_menu_state(self):
        body = self.client.get('/').get_data(as_text=True)
        first_link = re.search(r'<body[^>]*>.*?(<a [^>]*>)', body, re.S).group(1)
        self.assertEqual(first_link, '<a class="skip-link" href="#content">')
        self.assertIn('id="content" tabindex="-1"', body)
        self.assertIn('id="menu-toggle" aria-label="Toggle menu" aria-controls="sidebar" aria-expanded="false"', body)
        js = (ROOT / 'web' / 'static' / 'app.js').read_text(encoding='utf-8')
        self.assertIn("setAttribute('aria-expanded'", js)
        self.assertIn("event.key === 'Escape'", js)

    def test_css_rules_for_focus_tabs_and_phones(self):
        css = (ROOT / 'web' / 'static' / 'style.css').read_text(encoding='utf-8')
        block = css[css.index('/* Redesign Step 6'):]
        self.assertIn('a:focus-visible,button:focus-visible,summary:focus-visible', block)
        self.assertIn('progress.progress-track::-webkit-progress-value', block)
        self.assertIn('progress.progress-track::-moz-progress-bar', block)
        phone = block[block.index('@media(max-width:620px)'):]
        for rule in ('.section-tabs{display:grid', '.section-tab{', 'min-height:44px', '.heading-actions{width:100%'):
            self.assertIn(rule, phone)


if __name__ == '__main__':
    unittest.main()
