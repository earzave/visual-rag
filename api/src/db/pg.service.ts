import { Injectable, OnModuleDestroy } from '@nestjs/common';
import { Pool } from 'pg';

@Injectable()
export class PgService implements OnModuleDestroy {
  private pool?: Pool;

  private get p(): Pool {
    if (!this.pool) {
      this.pool = new Pool({
        host: process.env.POSTGRES_HOST ?? 'postgres',
        port: Number(process.env.POSTGRES_PORT ?? 5432),
        database: process.env.POSTGRES_DB ?? 'visualrag',
        user: process.env.POSTGRES_USER ?? 'visualrag',
        password: process.env.POSTGRES_PASSWORD ?? 'visualrag',
      });
    }
    return this.pool;
  }

  async query<T = Record<string, unknown>>(sql: string, params: unknown[] = []): Promise<T[]> {
    const res = await this.p.query(sql, params);
    return res.rows as T[];
  }

  async onModuleDestroy() {
    await this.pool?.end();
  }
}
