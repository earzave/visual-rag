import { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import { AppModule } from './app.module';
import { PgService } from './db/pg.service';
import { ResearchClient } from './research/research.client';

const png = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);

describe('API (con servicio de investigación y Postgres simulados)', () => {
  let app: INestApplication;
  const research = {
    ingest: jest.fn(async () => ({ id: 1, duplicate: false })),
    getImage: jest.fn(async (id: number) => ({ id })),
    reconstruct: jest.fn(async () => ({ png, codeBytes: '960' })),
    searchText: jest.fn(async () => ({ hits: [{ id: 1, score: 0.9 }] })),
    searchImage: jest.fn(async () => ({ hits: [] })),
    searchRegion: jest.fn(async () => ({ mode: 'windows', hits: [] })),
    reindex: jest.fn(async () => ({ reindexed: 3 })),
    health: jest.fn(async () => ({ status: 'ok' })),
  };
  const pg = { query: jest.fn() };

  beforeAll(async () => {
    const mod = await Test.createTestingModule({ imports: [AppModule] })
      .overrideProvider(ResearchClient).useValue(research)
      .overrideProvider(PgService).useValue(pg)
      .compile();
    app = mod.createNestApplication();
    await app.init();
  });
  afterAll(() => app.close());
  beforeEach(() => jest.clearAllMocks());

  it('POST /images reenvía la imagen y rechaza archivos que no son imagen', async () => {
    await request(app.getHttpServer()).post('/images').attach('file', png, { filename: 'a.png', contentType: 'image/png' }).expect(201);
    expect(research.ingest).toHaveBeenCalledTimes(1);
    await request(app.getHttpServer()).post('/images').attach('file', Buffer.from('x'), { filename: 'a.txt', contentType: 'text/plain' }).expect(400);
    await request(app.getHttpServer()).post('/images').expect(400);
    expect(research.ingest).toHaveBeenCalledTimes(1);
  });

  it('GET /images/:id valida el id y GET reconstruct devuelve PNG con cabecera de bytes', async () => {
    await request(app.getHttpServer()).get('/images/abc').expect(400);
    await request(app.getHttpServer()).get('/images/7').expect(200).expect({ id: 7 });
    const res = await request(app.getHttpServer()).get('/images/7/reconstruct?method=codes').expect(200);
    expect(res.headers['content-type']).toContain('image/png');
    expect(res.headers['x-code-bytes']).toBe('960');
    expect(research.reconstruct).toHaveBeenCalledWith(7, 'codes');
  });

  it('POST /search/text valida query y k', async () => {
    await request(app.getHttpServer()).post('/search/text').send({ query: 'perro', k: 5 }).expect(201);
    expect(research.searchText).toHaveBeenCalledWith('perro', 5);
    await request(app.getHttpServer()).post('/search/text').send({ query: '  ' }).expect(400);
    await request(app.getHttpServer()).post('/search/text').send({ query: 'x', k: 0 }).expect(400);
    await request(app.getHttpServer()).post('/search/text').send({ query: 'x', k: 1000 }).expect(400);
    await request(app.getHttpServer()).post('/search/text').send({ query: 'x' }).expect(201);
    expect(research.searchText).toHaveBeenLastCalledWith('x', 10);
  });

  it('POST /search/image y /search/region requieren imagen', async () => {
    await request(app.getHttpServer()).post('/search/image').field('k', '3').attach('file', png, { filename: 'q.png', contentType: 'image/png' }).expect(201);
    expect(research.searchImage).toHaveBeenCalledWith(expect.objectContaining({ originalname: 'q.png' }), 3);
    await request(app.getHttpServer()).post('/search/region').attach('file', png, { filename: 'r.png', contentType: 'image/png' }).expect(201);
    await request(app.getHttpServer()).post('/search/region').expect(400);
    await request(app.getHttpServer()).post('/search/image').field('k', 'abc').attach('file', png, { filename: 'q.png', contentType: 'image/png' }).expect(400);
  });

  it('GET /experiments/:id/metrics consulta Postgres y devuelve 404 si no existe', async () => {
    pg.query.mockResolvedValueOnce([]);
    await request(app.getHttpServer()).get('/experiments/9/metrics').expect(404);
    pg.query
      .mockResolvedValueOnce([{ id: 2, name: 'f2', phase: 2 }])
      .mockResolvedValueOnce([{ run_id: 1, name: 'recall@10', value: 0.5 }]);
    const res = await request(app.getHttpServer()).get('/experiments/2/metrics?name=recall@10').expect(200);
    expect(res.body.experiment.name).toBe('f2');
    expect(res.body.metrics).toHaveLength(1);
    expect(pg.query.mock.calls[2][1]).toEqual([2, 'recall@10']);
  });

  it('admin y health', async () => {
    await request(app.getHttpServer()).post('/admin/reindex').expect(201).expect({ reindexed: 3 });
    await request(app.getHttpServer()).get('/health').expect(200);
  });
});
