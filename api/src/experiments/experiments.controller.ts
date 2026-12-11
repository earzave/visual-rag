import { Controller, Get, NotFoundException, Param, ParseIntPipe, Query } from '@nestjs/common';
import { PgService } from '../db/pg.service';

@Controller('experiments')
export class ExperimentsController {
  constructor(private readonly pg: PgService) {}

  /** Métricas de las corridas de un experimento (tablas `runs` y `metrics`, cargadas con scripts/load_results_to_pg.py). */
  @Get(':id/metrics')
  async metrics(@Param('id', ParseIntPipe) id: number, @Query('name') name?: string) {
    const exp = await this.pg.query<{ id: number; name: string; phase: number }>(
      'SELECT id, name, phase FROM experiments WHERE id = $1',
      [id],
    );
    if (!exp.length) throw new NotFoundException('experimento no encontrado');
    const params: unknown[] = [id];
    let filter = '';
    if (name) {
      params.push(name);
      filter = ' AND m.name = $2';
    }
    const rows = await this.pg.query(
      `SELECT r.id AS run_id, r.seed, r.git_commit, r.status, m.name, m.value, m.split
         FROM runs r JOIN metrics m ON m.run_id = r.id
        WHERE r.experiment_id = $1${filter}
        ORDER BY r.id, m.name`,
      params,
    );
    return { experiment: exp[0], metrics: rows };
  }
}
