import { Controller, Get, Post } from '@nestjs/common';
import { ResearchClient } from '../research/research.client';

@Controller()
export class AdminController {
  constructor(private readonly research: ResearchClient) {}

  @Get('health')
  health() {
    return this.research.health().then((r) => ({ status: 'ok', research: r }));
  }

  @Post('admin/reindex')
  reindex() {
    return this.research.reindex();
  }
}
