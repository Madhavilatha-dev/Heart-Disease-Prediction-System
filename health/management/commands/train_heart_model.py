from django.core.management.base import BaseCommand
from health.models import Admin_Helath_CSV
from health.ml import train_and_save_model

class Command(BaseCommand):
    help = 'Train heart disease model and save artifact to disk'

    def add_arguments(self, parser):
        parser.add_argument('--csv', dest='csv', help='Path to CSV file to use for training; if omitted, uses Admin_Helath_CSV record id=1')

    def handle(self, *args, **options):
        csv = options.get('csv')
        if not csv:
            try:
                rec = Admin_Helath_CSV.objects.get(id=1)
                csv = rec.csv_file.path
            except Admin_Helath_CSV.DoesNotExist:
                self.stderr.write(self.style.ERROR('No Admin_Helath_CSV record found (id=1) and --csv not provided'))
                return
        self.stdout.write(f'Training model from: {csv}')
        res = train_and_save_model(csv)
        metrics = res.get('metrics') or {}
        self.stdout.write(self.style.SUCCESS(
            f"Trained model — accuracy={metrics.get('accuracy',0):.4f}, precision={metrics.get('precision',0):.4f}, recall={metrics.get('recall',0):.4f}, f1={metrics.get('f1',0):.4f}. Saved to {res['model_path']}"
        ))
