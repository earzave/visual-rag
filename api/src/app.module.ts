import { Module } from '@nestjs/common';
import { AdminController } from './admin/admin.controller';
import { PgService } from './db/pg.service';
import { ExperimentsController } from './experiments/experiments.controller';
import { ImagesController } from './images/images.controller';
import { ResearchClient } from './research/research.client';
import { SearchController } from './search/search.controller';

@Module({
  controllers: [ImagesController, SearchController, ExperimentsController, AdminController],
  providers: [ResearchClient, PgService],
})
export class AppModule {}
