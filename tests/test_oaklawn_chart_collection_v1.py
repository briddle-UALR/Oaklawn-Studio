"""Official-chart inventory and independent-source checks."""
from test_racing_verification_v1 import Base, KEY
import oaklawn_chart_collection_v1 as charts


class ChartInventoryTests(Base):
    def test_stored_result_has_an_official_chart_checklist(self):
        with self.conn() as conn:
            manifest, checklist = charts.live(conn, root=self.dir, staging=self.dir)
        self.assertEqual(manifest[0]['horse_count'], 6)
        self.assertEqual(manifest[0]['acquisition_status'], 'NEEDED')
        self.assertIn('equibase.com', checklist[0]['chart_url'])

    def test_chart_that_created_a_result_needs_independent_evidence(self):
        with self.conn() as conn:
            manifest = charts.build_manifest(conn, {KEY: ['official.pdf']}, chart_hashes={KEY: 'source-4'})
        self.assertEqual(manifest[0]['acquisition_status'], 'NEEDS_INDEPENDENT_SOURCE')
        self.assertEqual(charts.build_checklist(manifest)[0]['chart_url'], '')

    def test_independent_chart_already_on_file_is_listed_for_upload(self):
        with self.conn() as conn:
            manifest = charts.build_manifest(conn, {KEY: ['official.pdf']}, chart_hashes={KEY: 'independent'})
        self.assertEqual(manifest[0]['acquisition_status'], 'ON_FILE_NOT_UPLOADED')
        self.assertIn('official.pdf', charts.build_checklist(manifest)[0]['needed'])
